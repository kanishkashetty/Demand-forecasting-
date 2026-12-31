# Step 14: a private bucket for files and a private home for the Docker image.
# Run "terraform destroy"
terraform {
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }
}

provider "aws" {
  region = "ap-south-1" # Mumbai

  default_tags {
    tags = { project = "m5-demand" }
  }
}

resource "aws_s3_bucket" "models" {
  bucket_prefix = "m5-demand-" # AWS adds random numbers, because names are shared worldwide
  force_destroy = true         # lets "destroy" delete the bucket even if it has files
}

resource "aws_s3_bucket_public_access_block" "models" {
  bucket                  = aws_s3_bucket.models.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_ecr_repository" "api" {
  name         = "m5-api"
  force_delete = true
}

output "bucket" {
  value = aws_s3_bucket.models.bucket
}

output "image_repository" {
  value = aws_ecr_repository.api.name
}