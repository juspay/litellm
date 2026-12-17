export const STICKY_WEIGHT_FIELD = "sticky_weight";

export const isBlankStickyWeight = (value: unknown): boolean =>
  value === undefined || value === null || (typeof value === "string" && value.trim() === "");

/**
 * A deployment's relative capacity for the sticky-least-busy routers (e.g. 1 for a smaller GPU,
 * 2 for one twice as large). The router reads it from model_info and treats a missing weight as 1,
 * so the field is optional; anything filled in must be a positive finite number.
 */
export const parseStickyWeight = (value: unknown): number | null => {
  if (isBlankStickyWeight(value)) {
    return null;
  }
  const weight = Number(value);
  return Number.isFinite(weight) && weight > 0 ? weight : null;
};

export const withStickyWeight = (modelInfo: Record<string, unknown>, value: unknown): Record<string, unknown> => {
  const weight = parseStickyWeight(value);
  return weight === null ? modelInfo : { ...modelInfo, [STICKY_WEIGHT_FIELD]: weight };
};
