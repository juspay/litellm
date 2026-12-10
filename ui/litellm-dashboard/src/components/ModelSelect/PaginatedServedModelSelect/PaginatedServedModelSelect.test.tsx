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

const makePages = (models: { model_name: string; model_info?: { id: string } | null }[]) => ({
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
      { model_name: "gpt-4", model_info: { id: "model-1" } },
      { model_name: "gpt-4", model_info: { id: "model-2" } },
      { model_name: "claude-3", model_info: { id: "model-3" } },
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

  it("should deduplicate deployments that share the same model_name", async () => {
    renderWithProviders(<PaginatedServedModelSelect onChange={mockOnChange} />);

    await userEvent.click(screen.getByRole("combobox"));

    await waitFor(() => {
      expect(screen.getAllByTitle("gpt-4").length).toBe(1);
      expect(screen.getByTitle("claude-3")).toBeInTheDocument();
    });
  });

  it("should call onChange with model_name (not deployment id) on select", async () => {
    const user = userEvent.setup({ delay: null });
    renderWithProviders(<PaginatedServedModelSelect onChange={mockOnChange} />);

    await user.click(screen.getByRole("combobox"));
    const option = await screen.findByTitle("claude-3");
    await user.click(option);

    await waitFor(() => {
      expect(mockOnChange).toHaveBeenCalledWith(["claude-3"]);
    });
  });

  it("should skip models without a model_name", async () => {
    mockUseInfiniteModelInfo.mockReturnValue({
      ...defaultHookReturn,
      data: makePages([
        { model_name: "gpt-4", model_info: { id: "model-1" } },
        { model_name: "", model_info: { id: "model-2" } },
      ]),
    });

    renderWithProviders(<PaginatedServedModelSelect onChange={mockOnChange} />);

    await userEvent.click(screen.getByRole("combobox"));

    await waitFor(() => {
      expect(screen.getByTitle("gpt-4")).toBeInTheDocument();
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
