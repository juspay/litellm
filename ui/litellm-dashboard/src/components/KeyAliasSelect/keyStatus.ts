import type { KeyAliasInfo } from "../networking";

export type KeyStatus = "active" | "expired" | "blocked";

export function getKeyStatus(alias: KeyAliasInfo, now: Date = new Date()): KeyStatus {
  if (alias.blocked) return "blocked";
  if (alias.expires != null && new Date(alias.expires) < now) return "expired";
  return "active";
}

export const KEY_STATUS_LABEL: Record<KeyStatus, string> = {
  active: "Active",
  expired: "Expired",
  blocked: "Blocked",
};

export const KEY_STATUS_COLOR: Record<KeyStatus, string> = {
  active: "bg-green-100 text-green-800",
  expired: "bg-orange-100 text-orange-800",
  blocked: "bg-red-100 text-red-800",
};
