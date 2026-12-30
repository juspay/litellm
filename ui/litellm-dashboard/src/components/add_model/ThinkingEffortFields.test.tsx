import { act, fireEvent, renderHook, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Form } from "antd";
import type { FormInstance } from "antd";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { renderWithProviders } from "../../../tests/test-utils";
import { modelInfoCall } from "../networking";
import ThinkingEffortFields from "./ThinkingEffortFields";
import { describeThinkingEffort, requiresThinkingEffort } from "./thinking_effort";
import { useExistingThinkingEffort } from "./useExistingThinkingEffort";

vi.mock("../networking", () => ({ modelInfoCall: vi.fn() }));
vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => ({ accessToken: "token", userId: "admin", userRole: "Admin" }),
}));

const renderFields = (required: boolean, initialValues = {}) => {
  const { result } = renderHook(() => Form.useForm());
  const form: FormInstance = result.current[0];
  renderWithProviders(
    <Form form={form} initialValues={initialValues}>
      <ThinkingEffortFields required={required} />
    </Form>,
  );
  return form;
};

const errorsOf = async (form: FormInstance): Promise<string[]> => {
  let errors: string[] = [];
  await act(async () => {
    errors = await form.validateFields().then(
      () => [],
      (failure) => failure.errorFields.flatMap((field: { errors: string[] }) => field.errors),
    );
  });
  return errors;
};

describe("ThinkingEffortFields", () => {
  it("preselects nothing and blocks saving until the admin chooses", async () => {
    const form = renderFields(true);
    expect(screen.getByRole("radio", { name: "Yes" })).not.toBeChecked();
    expect(screen.getByRole("radio", { name: "No" })).not.toBeChecked();
    expect(await errorsOf(form)).toEqual(["Choose whether this model supports thinking"]);
  });

  it("needs nothing more for a non-thinking model", async () => {
    const form = renderFields(true);
    await userEvent.click(screen.getByRole("radio", { name: "No" }));
    expect(await errorsOf(form)).toEqual([]);
  });

  it("requires options and a default for a thinking model", async () => {
    const form = renderFields(true);
    await userEvent.click(screen.getByRole("radio", { name: "Yes" }));
    expect(await errorsOf(form)).toEqual(["Add at least one effort option", "Default thinking effort is required"]);
  });

  it("tells the admin that other values can be typed, and accepts one", async () => {
    const form = renderFields(true, { supports_thinking: true });
    const options = await screen.findByRole("combobox", { name: /Thinking Effort Options/ });
    await userEvent.click(options);
    expect(await screen.findByText(/Not in the list\? Type the value/)).toBeInTheDocument();
    await userEvent.type(options, "ultra", { skipClick: true });
    fireEvent.keyDown(options, { key: "Enter", keyCode: 13, which: 13 });
    expect(form.getFieldValue("thinking_effort_options")).toEqual(["ultra"]);
  });

  it("rejects a default that is not one of the options", async () => {
    const form = renderFields(true, {
      supports_thinking: true,
      thinking_effort_options: ["low"],
      default_thinking_effort: "max",
    });
    await waitFor(() => expect(screen.getByText("Default Thinking Effort")).toBeInTheDocument());
    expect(await errorsOf(form)).toEqual(["Default must be one of the options"]);
  });

  it("stays optional when not required", async () => {
    expect(await errorsOf(renderFields(false))).toEqual([]);
  });
});

describe("requiresThinkingEffort", () => {
  it.each([
    ["Hosted_Vllm", undefined, undefined, true],
    ["OpenAI_Compatible", "chat", undefined, true],
    ["Hosted_Vllm", "embedding", undefined, false],
    ["OpenAI", "chat", undefined, false],
    ["OpenAI", "chat", "https://api.openai.com/v1", false],
    ["OpenAI", "chat", "http://10.0.0.1/v1", true],
    ["MOONSHOT", "chat", "http://10.0.0.1/v1", true],
    ["Anthropic", "chat", "http://10.0.0.1", false],
  ])("%s %s %s -> %s", (provider, mode, apiBase, expected) => {
    expect(requiresThinkingEffort(provider, mode, apiBase)).toBe(expected);
  });
});

describe("describeThinkingEffort", () => {
  it("distinguishes unset, non-thinking and configured models", () => {
    expect(describeThinkingEffort({})).toBe("Not Set");
    expect(describeThinkingEffort({ thinking_effort_options: [] })).toBe("Non-thinking model");
    expect(describeThinkingEffort({ thinking_effort_options: ["low"], default_thinking_effort: "low" })).toBe(
      "low (default: low)",
    );
  });
});

describe("useExistingThinkingEffort", () => {
  const Harness = ({ form }: { form: FormInstance }) => {
    const existing = useExistingThinkingEffort(form);
    return (
      <Form form={form} initialValues={{ model_mappings: [{ public_name: "glm" }] }}>
        <Form.Item name="model_mappings" hidden>
          <input />
        </Form.Item>
        <ThinkingEffortFields required />
        <span>{existing ? `filled from ${existing}` : "new"}</span>
      </Form>
    );
  };

  beforeEach(() => vi.mocked(modelInfoCall).mockReset());

  it("fills in the options of the exact same name only", async () => {
    vi.mocked(modelInfoCall).mockResolvedValue({
      data: [
        { model_name: "glm-air", model_info: { thinking_effort_options: ["low"], default_thinking_effort: "low" } },
        { model_name: "glm", model_info: { thinking_effort_options: ["none", "max"], default_thinking_effort: "max" } },
      ],
    });
    const { result } = renderHook(() => Form.useForm());
    renderWithProviders(<Harness form={result.current[0]} />);
    await waitFor(() => expect(screen.getByText("filled from glm")).toBeInTheDocument(), { timeout: 3000 });
    expect(result.current[0].getFieldsValue()).toMatchObject({
      supports_thinking: true,
      thinking_effort_options: ["none", "max"],
      default_thinking_effort: "max",
    });
  });
});
