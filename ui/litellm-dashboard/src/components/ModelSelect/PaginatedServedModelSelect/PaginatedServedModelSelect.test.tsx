import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import React from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { renderWithProviders } from "../../../../tests/test-utils";
import { PaginatedServedModelSelect } from "./PaginatedServedModelSelect";

const mockFetchNextPage = vi.fn();

vi.mock("@/app/(dashboard)/hooks/models/useModels", () => ({
  useInfiniteModelInfo: vi.fn(),
}));

vi.mock("@tanstack/react-pacer/debouncer", async () => {
  const React = await vi.importActual<typeof import("react")>("react");
  return {
    useDebouncedState: (initial: string) => {
      const [value, setValue] = React.useState(initial);
      return [value, setValue];
    },
  };
});

import { useInfiniteModelInfo } from "@/app/(dashboard)/hooks/models/useModels";

const mockUseInfiniteModelInfo = vi.mocked(useInfiniteModelInfo);

const makePages = (
  models: { model_name: string; litellm_params?: { model?: string }; model_info?: { id: string } | null }[],
) => ({
  pages: [
    {
      data: models,
      total_count: models.length,
      current_page: 1,
      total_pages: 1,
      size: 50,
    },
  ],
});

type HookReturn = ReturnType<typeof useInfiniteModelInfo>;

const mockFallbackPages = () => {
  mockUseInfiniteModelInfo.mockReturnValue(
    makeHookReturn(makePages([{ model_name: "fallback-name", model_info: { id: "model-9" } }])),
  );
};

const makeHookReturn = (data: ReturnType<typeof makePages>): HookReturn =>
  ({
    data,
    fetchNextPage: mockFetchNextPage,
    hasNextPage: false,
    isFetchingNextPage: false,
    isLoading: false,
  }) as HookReturn;

describe("PaginatedServedModelSelect", () => {
  const mockOnChange = vi.fn();

  const defaultHookReturn = makeHookReturn(
    makePages([
      { model_name: "gpt-4-public", litellm_params: { model: "gpt-4-0613" }, model_info: { id: "model-1" } },
      { model_name: "gpt-4-public", litellm_params: { model: "gpt-4-0613" }, model_info: { id: "model-2" } },
      { model_name: "claude-3-public", litellm_params: { model: "anthropic.claude-3" }, model_info: { id: "model-3" } },
    ]),
  );

  beforeEach(() => {
    vi.clearAllMocks();
    mockUseInfiniteModelInfo.mockReturnValue(defaultHookReturn);
  });

  it("should render with served model placeholder", () => {
    renderWithProviders(<PaginatedServedModelSelect onChange={mockOnChange} />);

    expect(screen.getByRole("combobox")).toBeInTheDocument();
    expect(screen.getByText("Select a served model name")).toBeInTheDocument();
  });

  it("should list litellm_params.model values, not public model names", async () => {
    renderWithProviders(<PaginatedServedModelSelect onChange={mockOnChange} />);

    await userEvent.click(screen.getByRole("combobox"));

    await waitFor(() => {
      expect(screen.getAllByTitle("gpt-4-0613").length).toBe(1);
      expect(screen.getByTitle("anthropic.claude-3")).toBeInTheDocument();
    });
    expect(screen.queryByTitle("gpt-4-public")).not.toBeInTheDocument();
  });

  it("should call onChange with the served model name (not deployment id or public name) on select", async () => {
    const user = userEvent.setup({ delay: null });
    renderWithProviders(<PaginatedServedModelSelect onChange={mockOnChange} />);

    await user.click(screen.getByRole("combobox"));
    const option = await screen.findByTitle("anthropic.claude-3");
    await user.click(option);

    await waitFor(() => {
      expect(mockOnChange).toHaveBeenCalledWith(["anthropic.claude-3"]);
    });
  });

  it("should fall back to model_name when litellm_params.model is absent", async () => {
    mockFallbackPages();
    renderWithProviders(<PaginatedServedModelSelect onChange={mockOnChange} />);

    await userEvent.click(screen.getByRole("combobox"));

    await waitFor(() => {
      expect(screen.getByTitle("fallback-name")).toBeInTheDocument();
    });
  });

  it("should skip models without a served model or model_name", async () => {
    mockUseInfiniteModelInfo.mockReturnValue({
      ...defaultHookReturn,
      data: makePages([
        { model_name: "gpt-4-public", litellm_params: { model: "gpt-4-0613" }, model_info: { id: "model-1" } },
        { model_name: "", litellm_params: {}, model_info: { id: "model-2" } },
        { model_name: "", model_info: { id: "model-3" } },
      ]),
    });

    renderWithProviders(<PaginatedServedModelSelect onChange={mockOnChange} />);

    await userEvent.click(screen.getByRole("combobox"));

    await waitFor(() => {
      expect(screen.getByTitle("gpt-4-0613")).toBeInTheDocument();
      expect(screen.queryByTitle("")).not.toBeInTheDocument();
    });
  });

  it("should pass search to useInfiniteModelInfo when user types", async () => {
    const user = userEvent.setup();
    renderWithProviders(<PaginatedServedModelSelect onChange={mockOnChange} />);

    await user.click(screen.getByRole("combobox"));
    await user.keyboard("gpt");

    await waitFor(() => {
      expect(mockUseInfiniteModelInfo).toHaveBeenCalledWith(50, "gpt");
    });
  });
});
