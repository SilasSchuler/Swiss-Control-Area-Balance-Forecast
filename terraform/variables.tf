variable "project_id" {
  type    = string
  default = "swgr-515212"
}

variable "project_number" {
  type    = string
  default = "188882997982"
}

variable "region" {
  type    = string
  default = "europe-west6"
}

variable "github_repository" {
  description = "The only repository whose GitHub Actions may act as the pipeline service account."
  type        = string
  default     = "SilasSchuler/Swiss-Control-Area-Balance-Forecast"
}

variable "mlflow_version" {
  description = "Tag of the MLflow server image; matches the pin in containers/mlflow/dockerfile."
  type        = string
  default     = "3.17.0"
}

variable "mlflow_db_password_version" {
  description = "Raise by one to generate and store a new MLflow database password."
  type        = number
  default     = 1
}

variable "mlflow_extra_invokers" {
  description = "More principals that may call MLflow, e.g. [\"user:name@example.com\"]. Set in terraform.tfvars (gitignored)."
  type        = list(string)
  default     = []
}
