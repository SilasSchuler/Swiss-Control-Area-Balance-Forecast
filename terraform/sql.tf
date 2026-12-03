# Cloud SQL: database swgr (raw rows, clean and feature tables, forecasts) and database
# mlflow (tracking and registry). Only settings that differ from the defaults or matter
# for cost are written out; the rest stay as Cloud SQL set them on creation.
resource "google_sql_database_instance" "main" {
  name                = "swgr-pg"
  database_version    = "POSTGRES_18"
  region              = var.region
  deletion_protection = true

  settings {
    tier                        = "db-f1-micro"
    edition                     = "ENTERPRISE"
    availability_type           = "ZONAL"
    disk_size                   = 10
    enable_dataplex_integration = true # set by Cloud SQL on creation

    backup_configuration {
      enabled = false
    }

    ip_configuration {
      ipv4_enabled = true # reached only through the Cloud SQL Auth Proxy and Cloud Run's connector
    }
  }

  lifecycle {
    prevent_destroy = true
  }
}

resource "google_sql_database" "swgr" {
  name     = "swgr"
  instance = google_sql_database_instance.main.name

  lifecycle {
    prevent_destroy = true
  }
}

resource "google_sql_database" "mlflow" {
  name     = "mlflow"
  instance = google_sql_database_instance.main.name

  lifecycle {
    prevent_destroy = true
  }
}
