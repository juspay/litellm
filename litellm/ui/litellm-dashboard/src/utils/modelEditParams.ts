import { isMaskedSecret } from "./maskedSecretUtils";

const FORM_PARAMS = new Set([
  "api_base",
  "custom_llm_provider",
  "organization",
  "tpm",
  "rpm",
  "max_retries",
  "timeout",
  "stream_timeout",
  "model",
  "input_cost_per_token",
  "output_cost_per_token",
  "cache_read_input_token_cost",
  "cache_creation_input_token_cost",
  "cache_creation_input_token_cost_above_1hr",
  "litellm_credential_name",
  "cache_control_injection_points",
  "vector_store_ids",
  "guardrails",
  "tags",
]);

// The proxy returns these URL fields with embedded credentials removed (userinfo, credential query parameters).
// Sending one back unedited would overwrite the stored authenticated URL with the stripped one.
const SERVER_SANITIZED_PARAMS: ReadonlySet<string> = new Set(["api_base", "base_url", "aws_bedrock_runtime_endpoint"]);

export const editableModelExtraParams = (params: Record<string, unknown>): Record<string, unknown> =>
  Object.fromEntries(
    Object.entries(params).filter(
      ([key, value]) => !FORM_PARAMS.has(key) && !SERVER_SANITIZED_PARAMS.has(key) && !isMaskedSecret(value),
    ),
  );

// api_base belongs in the save payload only when the operator changed it: the stored value may carry credentials the
// form never saw, and callers without topology access get no api_base to start from.
export const editedApiBase = (submitted: string | undefined, loaded: unknown): { api_base?: string } =>
  (submitted ?? "") === (typeof loaded === "string" ? loaded : "") ? {} : { api_base: submitted };

export const parseModelExtraParams = (value: string | undefined): Record<string, unknown> | null => {
  try {
    const parsed: unknown = JSON.parse(value?.trim() || "{}");
    return parsed !== null && typeof parsed === "object" && !Array.isArray(parsed)
      ? (parsed as Record<string, unknown>)
      : null;
  } catch {
    return null;
  }
};
