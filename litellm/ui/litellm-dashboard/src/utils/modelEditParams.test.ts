import { describe, expect, it } from "vitest";
import { editableModelExtraParams, editedApiBase } from "./modelEditParams";

describe("editableModelExtraParams", () => {
  it("keeps URL fields the proxy strips of credentials out of the editable JSON", () => {
    const loaded = {
      api_base: "https://gpu.internal/v1",
      base_url: "https://base.internal/v1",
      aws_bedrock_runtime_endpoint: "https://bedrock.internal",
      vertex_project: "proj-1",
      temperature: 0.2,
    };

    expect(editableModelExtraParams(loaded)).toEqual({ vertex_project: "proj-1", temperature: 0.2 });
  });
});

describe("editedApiBase", () => {
  it.each([
    ["https://gpu.internal/v1", "https://gpu.internal/v1"],
    [undefined, undefined],
    ["", undefined],
    [undefined, ""],
  ])("leaves api_base out when the field still holds what was loaded (%s, %s)", (submitted, loaded) => {
    expect(editedApiBase(submitted, loaded)).toEqual({});
  });

  it.each([
    ["https://new.internal/v1", "https://gpu.internal/v1", "https://new.internal/v1"],
    ["https://new.internal/v1", undefined, "https://new.internal/v1"],
    ["", "https://gpu.internal/v1", ""],
  ])("sends the operator's edit (%s over %s)", (submitted, loaded, sent) => {
    expect(editedApiBase(submitted, loaded)).toEqual({ api_base: sent });
  });
});
