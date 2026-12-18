import type { KeyAliasInfo } from "@/components/networking";

export type KeyAliasOption = string | KeyAliasInfo;
export type KeyAliasStatus = "active" | "expired" | "blocked" | "unknown";

export const keyAliasValue = (alias: KeyAliasOption): string => (typeof alias === "string" ? alias : alias.key_alias);

export function getKeyAliasStatus(alias: KeyAliasOption, now: Date = new Date()): KeyAliasStatus {
  if (typeof alias === "string") return "unknown";
  if (alias.blocked === undefined && alias.expires === undefined) return "unknown";
  if (alias.blocked === true) return "blocked";
  if (alias.expires != null) {
    const expiry = alias.expires instanceof Date ? alias.expires : new Date(alias.expires);
    if (!Number.isNaN(expiry.getTime()) && expiry < now) return "expired";
  }
  return "active";
}
