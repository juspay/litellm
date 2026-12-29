import { provider_map } from "../provider_info_helpers";

export const EFFORT_SUGGESTIONS = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];

const ALWAYS_SELF_HOSTED = ["Hosted_Vllm", "VLLM", "OpenAI_Compatible"];
const OFFICIAL_HOSTS: Record<string, string[]> = {
  openai: ["api.openai.com"],
  moonshot: ["api.moonshot.ai", "api.moonshot.cn"],
};
const CHAT_MODES = ["chat", "completion", "responses"];

export interface ThinkingEffortFormValues {
  supports_thinking?: boolean;
  thinking_effort_options?: string[];
  default_thinking_effort?: string;
}

interface ThinkingEffortModelInfo {
  thinking_effort_options?: string[] | null;
  default_thinking_effort?: string | null;
}

const hostOf = (apiBase: string): string => {
  try {
    return new URL(apiBase).hostname;
  } catch {
    return "";
  }
};

export const isChatMode = (mode?: string | null): boolean => !mode || CHAT_MODES.includes(mode);

export const requiresThinkingEffort = (
  provider: string | undefined,
  mode?: string | null,
  apiBase?: string | null,
): boolean => {
  if (!provider || !isChatMode(mode)) return false;
  if (ALWAYS_SELF_HOSTED.includes(provider)) return true;
  const officialHosts = OFFICIAL_HOSTS[provider_map[provider] ?? provider.toLowerCase()];
  if (!officialHosts || !apiBase) return false;
  const host = hostOf(apiBase);
  return !officialHosts.some((official) => host === official || host.endsWith(`.${official}`));
};

export const thinkingEffortToModelInfo = (values: ThinkingEffortFormValues): ThinkingEffortModelInfo => {
  if (values.supports_thinking === undefined || values.supports_thinking === null) return {};
  if (!values.supports_thinking) return { thinking_effort_options: [] };
  return {
    thinking_effort_options: values.thinking_effort_options ?? [],
    default_thinking_effort: values.default_thinking_effort,
  };
};

export const thinkingEffortToFormValues = (modelInfo?: ThinkingEffortModelInfo | null): ThinkingEffortFormValues => {
  const options = modelInfo?.thinking_effort_options;
  if (!Array.isArray(options)) return {};
  if (options.length === 0) return { supports_thinking: false };
  return {
    supports_thinking: true,
    thinking_effort_options: options,
    default_thinking_effort: modelInfo?.default_thinking_effort ?? undefined,
  };
};

export const describeThinkingEffort = (modelInfo?: ThinkingEffortModelInfo | null): string => {
  const options = modelInfo?.thinking_effort_options;
  if (!Array.isArray(options)) return "Not Set";
  if (options.length === 0) return "Non-thinking model";
  return `${options.join(", ")} (default: ${modelInfo?.default_thinking_effort ?? "not set"})`;
};
