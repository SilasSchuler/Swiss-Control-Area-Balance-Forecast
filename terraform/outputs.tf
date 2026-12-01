output "mlflow_url" {
  description = "MLflow server: set as GitHub variable MLFLOW_TRACKING_URI."
  value       = google_cloud_run_v2_service.mlflow.uri
}

output "mlflow_image" {
  description = "Tag to build and push from containers/mlflow before the first full apply."
  value       = local.mlflow_image
}
