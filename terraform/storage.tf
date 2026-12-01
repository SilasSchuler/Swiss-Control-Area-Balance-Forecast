# Raw snapshots (raw/), the feature store (features/) and the MLflow artifacts (mlflow/).
# Source of truth of the pipeline, so no plan may destroy it.
resource "google_storage_bucket" "data" {
  name                        = "${var.project_id}-swgr"
  location                    = "EUROPE-WEST6"
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"

  versioning {
    enabled = true
  }

  lifecycle {
    prevent_destroy = true
  }
}
