# GCS (Google Cloud Storage) Bucket Logging on LiteLLM Gateway 

This folder contains the GCS Bucket Logging integration for LiteLLM Gateway. 

## Folder Structure 

- `gcs_bucket.py`: This is the main file that handles failure/success logging to GCS Bucket
- `gcs_bucket_base.py`: This file contains the GCSBucketBase class which handles Authentication for GCS Buckets
- `gcs_logger.py`: Request and response archive, one JSON object per request, written to separate success and error buckets

## Request and response archive

`gcs_logger.py` keeps a copy of every request and its response, which
`gcs_bucket.py` does not, since that one stores the standard logging payload.
The two are independent, so enable either or both.

```yaml
litellm_settings:
  callbacks: litellm.integrations.gcs_bucket.gcs_logger.logger_instance

environment_variables:
  GCS_SUCCESS_BUCKET_NAME: "litellm-success-logs"
  GCS_ERROR_BUCKET_NAME: "litellm-error-logs"
  GCS_PATH_SERVICE_ACCOUNT: "/path/to/service-account.json"
```

A success and a failure go to their own bucket, and the object name is hive
partitioned by the date of the write:

```
success/date=2026-03-04/05-06-07_chatcmpl-1.json
failure/date=2026-03-04/05-06-07_9f2c1a4e.json
```

Each object is a single line of JSON, which BigQuery loads as
`NEWLINE_DELIMITED_JSON` with a `date` partition column. The corpus is not
redacted, so point the buckets at storage with the retention you want for
prompts and completions.

## Further Reading
- [Doc setting up GCS Bucket Logging on LiteLLM Proxy (Gateway)](https://docs.litellm.ai/docs/observability/gcs_bucket_integration)
- [Doc on Key / Team Based logging with GCS](https://docs.litellm.ai/docs/proxy/team_logging)