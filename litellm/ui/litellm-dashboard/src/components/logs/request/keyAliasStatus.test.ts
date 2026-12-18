import { describe, expect, it } from "vitest";

import { getKeyAliasStatus, keyAliasValue } from "./keyAliasStatus";

describe("keyAliasValue", () => {
  it("maps legacy strings and detailed response objects to the alias value", () => {
    expect(keyAliasValue("legacy-alias")).toBe("legacy-alias");
    expect(keyAliasValue({ key_alias: "detailed-alias", blocked: false })).toBe("detailed-alias");
  });
});

describe("getKeyAliasStatus", () => {
  const now = new Date("2026-07-23T00:00:00Z");

  it("keeps status unknown when optional status fields are omitted", () => {
    expect(getKeyAliasStatus("legacy-alias", now)).toBe("unknown");
    expect(getKeyAliasStatus({ key_alias: "no-status" }, now)).toBe("unknown");
  });

  it("accepts string and Date expiry values", () => {
    expect(getKeyAliasStatus({ key_alias: "past", expires: "2026-07-22T23:59:59Z" }, now)).toBe("expired");
    expect(getKeyAliasStatus({ key_alias: "future", expires: new Date("2026-07-24T00:00:00Z") }, now)).toBe("active");
  });

  it("gives blocked precedence over expiry", () => {
    expect(getKeyAliasStatus({ key_alias: "blocked", blocked: true, expires: "2020-01-01T00:00:00Z" }, now)).toBe(
      "blocked",
    );
  });
});
