# MLflow tracking server and model registry on Cloud Run.
#
#   GitHub Actions / laptop --(ID token, roles/run.invoker)--> Cloud Run "mlflow"
#   Cloud Run --(built-in Cloud SQL connection)--> database "mlflow" on swgr-pg
#   Cloud Run --(service account)--> gs://<bucket>/mlflow/ (model files)
#
# Private: no allUsers invoker. Scales to zero, so it costs close to nothing while idle.
# The database password is ephemeral: generated during apply and passed only to
# write-only fields (the SQL user and the secret), so it never lands in the state.
# A new value is written only when var.mlflow_db_password_version goes up.

locals {
  mlflow_image = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.containers.repository_id}/mlflow:${var.mlflow_version}"
}

resource "google_artifact_registry_repository" "containers" {
  location      = var.region
  repository_id = "containers"
  format        = "DOCKER"
  description   = "Images of the forecast services (MLflow server)"
}

# --- database login

ephemeral "random_password" "mlflow_db" {
  length  = 32
  special = false # part of a URL: letters and digits need no escaping
}

resource "google_sql_user" "mlflow" {
  name                = "mlflow"
  instance            = google_sql_database_instance.main.name
  password_wo         = ephemeral.random_password.mlflow_db.result
  password_wo_version = var.mlflow_db_password_version
}

resource "google_secret_manager_secret" "mlflow_backend_uri" {
  secret_id = "mlflow-backend-uri"

  replication {
    user_managed {
      replicas {
        location = var.region
      }
    }
  }
}

resource "google_secret_manager_secret_version" "mlflow_backend_uri" {
  secret = google_secret_manager_secret.mlflow_backend_uri.id
  # Read by `mlflow server` as MLFLOW_BACKEND_STORE_URI; the socket path is Cloud Run's Cloud SQL mount.
  secret_data_wo         = "postgresql+psycopg2://${google_sql_user.mlflow.name}:${ephemeral.random_password.mlflow_db.result}@/${google_sql_database.mlflow.name}?host=/cloudsql/${google_sql_database_instance.main.connection_name}"
  secret_data_wo_version = var.mlflow_db_password_version
}

# --- what the server may do

resource "google_service_account" "mlflow" {
  account_id   = "mlflow-server"
  display_name = "MLflow tracking server (Cloud Run)"
}

resource "google_project_iam_member" "mlflow_cloudsql_client" {
  project = var.project_id
  role    = "roles/cloudsql.client"
  member  = "serviceAccount:${google_service_account.mlflow.email}"
}

resource "google_secret_manager_secret_iam_member" "mlflow_backend_uri" {
  secret_id = google_secret_manager_secret.mlflow_backend_uri.id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.mlflow.email}"
}

# Whole bucket: MLflow lists artifact folders, which a prefix condition would block.
resource "google_storage_bucket_iam_member" "mlflow_artifacts" {
  bucket = google_storage_bucket.data.name
  role   = "roles/storage.objectAdmin"
  member = "serviceAccount:${google_service_account.mlflow.email}"
}

# --- the server

resource "google_cloud_run_v2_service" "mlflow" {
  name                = "mlflow"
  location            = var.region
  ingress             = "INGRESS_TRAFFIC_ALL" # reachable from GitHub, but every call needs an ID token
  deletion_protection = false

  template {
    service_account = google_service_account.mlflow.email

    scaling {
      min_instance_count = 0
      max_instance_count = 1 # one server: db-f1-micro allows only a few connections
    }

    volumes {
      name = "cloudsql"
      cloud_sql_instance {
        instances = [google_sql_database_instance.main.connection_name]
      }
    }

    containers {
      image   = local.mlflow_image
      command = ["mlflow"]
      args = [
        "server",
        "--host", "0.0.0.0",
        "--port", "8080",
        # Each uvicorn worker loads all of mlflow (~400 MiB); two plus the parent passed 1 GiB.
        "--workers", "1",
        "--artifacts-destination", "gs://${google_storage_bucket.data.name}/mlflow",
        # Host check (as in docker-compose.yml): the run.app address, and localhost for
        # `gcloud run services proxy`.
        "--allowed-hosts", "*.run.app,localhost:*",
      ]

      ports {
        container_port = 8080
      }

      env {
        name = "MLFLOW_BACKEND_STORE_URI"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.mlflow_backend_uri.secret_id
            version = "latest"
          }
        }
      }

      resources {
        limits = {
          cpu    = "1"
          memory = "2Gi" # 1Gi ran out (see --workers); billed only while an instance runs
        }
        cpu_idle          = true
        startup_cpu_boost = true
      }

      volume_mounts {
        name       = "cloudsql"
        mount_path = "/cloudsql"
      }

      # The first start creates MLflow's tables in the empty database: allow up to 2 minutes.
      startup_probe {
        tcp_socket {
          port = 8080
        }
        period_seconds    = 5
        timeout_seconds   = 3
        failure_threshold = 24
      }
    }
  }

  depends_on = [
    google_secret_manager_secret_version.mlflow_backend_uri,
    google_secret_manager_secret_iam_member.mlflow_backend_uri,
    google_project_iam_member.mlflow_cloudsql_client,
    google_storage_bucket_iam_member.mlflow_artifacts,
  ]
}

# --- who may call it. The project owner may already; GitHub Actions act as gh-pipeline.

resource "google_cloud_run_v2_service_iam_member" "mlflow_invoker_pipeline" {
  name     = google_cloud_run_v2_service.mlflow.name
  location = google_cloud_run_v2_service.mlflow.location
  role     = "roles/run.invoker"
  member   = "serviceAccount:${google_service_account.pipeline.email}"
}

resource "google_cloud_run_v2_service_iam_member" "mlflow_invoker_extra" {
  for_each = toset(var.mlflow_extra_invokers)
  name     = google_cloud_run_v2_service.mlflow.name
  location = google_cloud_run_v2_service.mlflow.location
  role     = "roles/run.invoker"
  member   = each.value
}
