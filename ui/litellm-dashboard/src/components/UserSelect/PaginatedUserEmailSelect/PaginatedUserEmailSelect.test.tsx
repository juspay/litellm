import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import React from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { renderWithProviders } from "../../../../tests/test-utils";
import { PaginatedUserEmailSelect } from "./PaginatedUserEmailSelect";

const mockFetchNextPage = vi.fn();

vi.mock("@/app/(dashboard)/hooks/users/useUsers", () => ({
  useInfiniteUsers: vi.fn(),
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

import { useInfiniteUsers } from "@/app/(dashboard)/hooks/users/useUsers";

const mockUseInfiniteUsers = vi.mocked(useInfiniteUsers);

const makePages = (users: { user_email: string | null }[]) => ({
  pages: [
    {
      users,
      page: 1,
      page_size: 50,
      total: users.length,
      total_pages: 1,
    },
  ],
});

type HookReturn = ReturnType<typeof useInfiniteUsers>;

const makeHookReturn = (data: ReturnType<typeof makePages>): HookReturn =>
  ({
    data,
    fetchNextPage: mockFetchNextPage,
    hasNextPage: false,
    isFetchingNextPage: false,
    isLoading: false,
  }) as HookReturn;

describe("PaginatedUserEmailSelect", () => {
  const mockOnChange = vi.fn();

  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("should render with user email placeholder", () => {
    mockUseInfiniteUsers.mockReturnValue(
      makeHookReturn(makePages([{ user_email: "a@example.com" }])),
    );

    renderWithProviders(<PaginatedUserEmailSelect onChange={mockOnChange} />);

    expect(screen.getByRole("combobox")).toBeInTheDocument();
    expect(screen.getByText("Select a user email")).toBeInTheDocument();
  });

  it("should deduplicate users that share the same email", async () => {
    mockUseInfiniteUsers.mockReturnValue(
      makeHookReturn(
        makePages([
          { user_email: "shared@example.com" },
          { user_email: "shared@example.com" },
          { user_email: "other@example.com" },
        ]),
      ),
    );

    renderWithProviders(<PaginatedUserEmailSelect onChange={mockOnChange} />);

    await userEvent.click(screen.getByRole("combobox"));

    await waitFor(() => {
      expect(screen.getAllByTitle("shared@example.com").length).toBe(1);
      expect(screen.getByTitle("other@example.com")).toBeInTheDocument();
    });
  });

  it("should skip users without an email", async () => {
    mockUseInfiniteUsers.mockReturnValue(
      makeHookReturn(makePages([{ user_email: "a@example.com" }, { user_email: null }])),
    );

    renderWithProviders(<PaginatedUserEmailSelect onChange={mockOnChange} />);

    await userEvent.click(screen.getByRole("combobox"));

    await waitFor(() => {
      expect(screen.getByTitle("a@example.com")).toBeInTheDocument();
    });
  });

  it("should call onChange with selected emails as an array", async () => {
    const user = userEvent.setup({ delay: null });
    mockUseInfiniteUsers.mockReturnValue(
      makeHookReturn(makePages([{ user_email: "a@example.com" }, { user_email: "b@example.com" }])),
    );

    const Container = () => {
      const [value, setValue] = React.useState<string[]>([]);
      return (
        <PaginatedUserEmailSelect
          value={value}
          onChange={(v) => {
            setValue(v as string[]);
            mockOnChange(v);
          }}
        />
      );
    };
    renderWithProviders(<Container />);

    await user.click(screen.getByRole("combobox"));
    const first = await screen.findByTitle("a@example.com");
    await user.click(first);
    await user.click(screen.getByRole("combobox"));
    const second = await screen.findByTitle("b@example.com");
    await user.click(second);

    await waitFor(() => {
      expect(mockOnChange).toHaveBeenLastCalledWith(["a@example.com", "b@example.com"]);
    });
  });

  it("should pass search to useInfiniteUsers when user types", async () => {
    const user = userEvent.setup();
    mockUseInfiniteUsers.mockReturnValue(
      makeHookReturn(makePages([{ user_email: "a@example.com" }])),
    );

    renderWithProviders(<PaginatedUserEmailSelect onChange={mockOnChange} />);

    await user.click(screen.getByRole("combobox"));
    await user.keyboard("exam");

    await waitFor(() => {
      expect(mockUseInfiniteUsers).toHaveBeenCalledWith(50, "exam");
    });
  });
});
