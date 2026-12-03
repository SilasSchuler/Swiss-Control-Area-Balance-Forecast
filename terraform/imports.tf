# Resources created by hand on 19.11.2026, before Terraform. Each block adopted one into
# the state without recreating it; once imported, a block is a no-op. The id format of
# each resource type is under "Import" on its page in the Google provider docs.

locals {
  pipeline_sa = "gh-pipeline@${var.project_id}.iam.gserviceaccount.com"
}

import {
  to = google_storage_bucket.data
  id = "${var.project_id}-swgr"
}

import {
  to = google_sql_database_instance.main
  id = "projects/${var.project_id}/instances/swgr-pg"
}

import {
  to = google_sql_database.swgr
  id = "projects/${var.project_id}/instances/swgr-pg/databases/swgr"
}

import {
  to = google_sql_database.mlflow
  id = "projects/${var.project_id}/instances/swgr-pg/databases/mlflow"
}

import {
  to = google_service_account.pipeline
  id = "projects/${var.project_id}/serviceAccounts/${local.pipeline_sa}"
}

import {
  to = google_iam_workload_identity_pool.github
  id = "projects/${var.project_id}/locations/global/workloadIdentityPools/github"
}

import {
  to = google_iam_workload_identity_pool_provider.github
  id = "projects/${var.project_id}/locations/global/workloadIdentityPools/github/providers/github-repo"
}

import {
  to = google_service_account_iam_member.pipeline_wif
  id = "projects/${var.project_id}/serviceAccounts/${local.pipeline_sa} roles/iam.workloadIdentityUser principalSet://iam.googleapis.com/projects/${var.project_number}/locations/global/workloadIdentityPools/github/attribute.repository/${var.github_repository}"
}

import {
  to = google_project_iam_member.pipeline_cloudsql_client
  id = "${var.project_id} roles/cloudsql.client serviceAccount:${local.pipeline_sa}"
}

import {
  to = google_storage_bucket_iam_member.pipeline_object_admin
  id = "b/${var.project_id}-swgr roles/storage.objectAdmin serviceAccount:${local.pipeline_sa}"
}
