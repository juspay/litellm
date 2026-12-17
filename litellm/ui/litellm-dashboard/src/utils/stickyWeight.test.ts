import { describe, expect, it } from "vitest";
import { parseStickyWeight, withStickyWeight } from "./stickyWeight";

describe("parseStickyWeight", () => {
  it.each([
    [2, 2],
    ["1.5", 1.5],
    [" 3 ", 3],
  ])("reads %j as the weight %d", (value, expected) => {
    expect(parseStickyWeight(value)).toBe(expected);
  });

  it.each([undefined, null, "", "  ", 0, -1, "0", "heavy", Number.POSITIVE_INFINITY, Number.NaN])(
    "rejects %j",
    (value) => {
      expect(parseStickyWeight(value)).toBeNull();
    },
  );
});

describe("withStickyWeight", () => {
  it("stores a valid weight as a number next to the other model_info fields", () => {
    expect(withStickyWeight({ id: "d1", base_model: "m" }, "2")).toEqual({
      id: "d1",
      base_model: "m",
      sticky_weight: 2,
    });
  });

  it("keeps the stored weight when the field is empty or invalid", () => {
    const modelInfo = { id: "d1", sticky_weight: 3 };
    expect(withStickyWeight(modelInfo, "")).toBe(modelInfo);
    expect(withStickyWeight(modelInfo, 0)).toBe(modelInfo);
  });
});
