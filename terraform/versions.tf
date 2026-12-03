# Terraform for the GCP resources of the Swissgrid forecast (MS3).
#
# State lives in the versioned bucket gs://swgr-515212-tfstate, never in git: it
# holds generated secrets (the MLflow database password). That bucket was created
# by hand once (it cannot hold the state that creates it).
#
#   gcloud auth application-default login
#   terraform init
#   terraform plan

terraform {
  required_version = ">= 1.11" # ephemeral values and write-only attributes (mlflow.tf)

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = ">= 6.0, < 9.0" # exact version pinned in .terraform.lock.hcl
    }
    random = {
      source  = "hashicorp/random"
      version = ">= 3.7" # ephemeral random_password
    }
  }

  backend "gcs" {
    bucket = "swgr-515212-tfstate"
    prefix = "swgr"
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}
