import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, it, expect, vi, beforeEach } from "vitest";
import { STACKED_USAGE_PALETTE } from "@/components/shared/charts";
import UserAgentActivity from "./user_agent_activity";
import * as networking from "./networking";

// Mock the networking module
vi.mock("./networking", () => ({
  userAgentSummaryCall: vi.fn(),
  tagDauCall: vi.fn(),
  tagWauCall: vi.fn(),
  tagMauCall: vi.fn(),
  tagDistinctCall: vi.fn(),
  leaderboardCall: vi.fn(),
  userDauCall: vi.fn(),
  userWauCall: vi.fn(),
  userMauCall: vi.fn(),
  perUserAnalyticsCall: vi.fn(),
}));

describe("UserAgentActivity", () => {
  const mockUserAgentSummaryCall = vi.mocked(networking.userAgentSummaryCall);
  const mockTagDauCall = vi.mocked(networking.tagDauCall);
  const mockTagWauCall = vi.mocked(networking.tagWauCall);
  const mockTagMauCall = vi.mocked(networking.tagMauCall);
  const mockTagDistinctCall = vi.mocked(networking.tagDistinctCall);
  const mockPerUserAnalyticsCall = vi.mocked(networking.perUserAnalyticsCall);
  const mockLeaderboardCall = vi.mocked(networking.leaderboardCall);
  const mockUserDauCall = vi.mocked(networking.userDauCall);
  const mockUserWauCall = vi.mocked(networking.userWauCall);
  const mockUserMauCall = vi.mocked(networking.userMauCall);

  const mockDistinctTagsData = {
    results: [{ tag: "User-Agent: Chrome/1.0" }, { tag: "User-Agent: Firefox/2.0" }, { tag: "User-Agent: Safari/3.0" }],
  };

  const mockSummaryData = {
    results: [
      {
        tag: "User-Agent: Chrome/1.0",
        unique_users: 100,
        total_requests: 1000,
        successful_requests: 950,
        failed_requests: 50,
        total_tokens: 50000,
        total_spend: 25.5,
      },
      {
        tag: "User-Agent: Firefox/2.0",
        unique_users: 80,
        total_requests: 800,
        successful_requests: 760,
        failed_requests: 40,
        total_tokens: 40000,
        total_spend: 20.3,
      },
    ],
  };

  const mockDauData = {
    results: [
      {
        tag: "User-Agent: Chrome/1.0",
        active_users: 50,
        date: "2025-01-01",
      },
      {
        tag: "User-Agent: Firefox/2.0",
        active_users: 30,
        date: "2025-01-01",
      },
    ],
  };

  const mockWauData = {
    results: [
      {
        tag: "User-Agent: Chrome/1.0",
        active_users: 200,
        date: "Week 1 (Jan 1)",
      },
    ],
  };

  const mockMauData = {
    results: [
      {
        tag: "User-Agent: Chrome/1.0",
        active_users: 500,
        date: "Month 1 (Jan)",
      },
    ],
  };

  const defaultProps = {
    accessToken: "test-token",
    userRole: "Admin",
    dateValue: {
      from: new Date("2025-01-01"),
      to: new Date("2025-01-31"),
    },
  };

  beforeEach(() => {
    mockUserAgentSummaryCall.mockClear();
    mockTagDauCall.mockClear();
    mockTagWauCall.mockClear();
    mockTagMauCall.mockClear();
    mockTagDistinctCall.mockClear();
    mockPerUserAnalyticsCall.mockClear();
    mockLeaderboardCall.mockClear();
    mockUserDauCall.mockClear();
    mockUserWauCall.mockClear();
    mockUserMauCall.mockClear();

    mockTagDistinctCall.mockResolvedValue(mockDistinctTagsData);
    mockUserAgentSummaryCall.mockResolvedValue(mockSummaryData);
    mockTagDauCall.mockResolvedValue(mockDauData);
    mockTagWauCall.mockResolvedValue(mockWauData);
    mockTagMauCall.mockResolvedValue(mockMauData);
    mockLeaderboardCall.mockResolvedValue({ results: [], total_count: 0 });
    mockUserDauCall.mockResolvedValue({ results: [] });
    mockUserWauCall.mockResolvedValue({ results: [] });
    mockUserMauCall.mockResolvedValue({ results: [] });
    mockPerUserAnalyticsCall.mockResolvedValue({
      results: [],
      total_count: 0,
      page: 1,
      page_size: 50,
      total_pages: 0,
    });
  });

  it("should render summary cards with user agent data", async () => {
    render(<UserAgentActivity {...defaultProps} />);

    // Wait for data to load
    await waitFor(() => {
      expect(mockUserAgentSummaryCall).toHaveBeenCalled();
      expect(mockTagDistinctCall).toHaveBeenCalled();
    });

    // Check that summary section is displayed
    expect(screen.getByText("Summary by User Agent")).toBeInTheDocument();
    expect(screen.getByText("Performance metrics for different user agents")).toBeInTheDocument();

    // Check that user agent cards are displayed
    await waitFor(() => {
      expect(screen.getAllByText("Chrome/1.0").length).toBeGreaterThan(0);
      expect(screen.getAllByText("Firefox/2.0").length).toBeGreaterThan(0);
    });

    // Check that metrics are displayed
    expect(screen.getAllByText("Success Requests").length).toBeGreaterThan(0);
    expect(screen.getAllByText("Total Tokens").length).toBeGreaterThan(0);
    expect(screen.getAllByText("Total Cost").length).toBeGreaterThan(0);
  });

  it("should switch between DAU, WAU, and MAU tabs", async () => {
    render(<UserAgentActivity {...defaultProps} />);

    // Wait for data to load
    await waitFor(() => {
      expect(mockTagDauCall).toHaveBeenCalled();
      expect(mockTagWauCall).toHaveBeenCalled();
      expect(mockTagMauCall).toHaveBeenCalled();
    });

    // Check default DAU tab content
    expect(screen.getByText("Daily Active Users - Last 7 Days")).toBeInTheDocument();

    // Find all WAU tab buttons (there might be multiple)
    const wauTabs = screen.getAllByText("WAU");
    fireEvent.click(wauTabs[0]);

    // Check WAU tab content
    await waitFor(() => {
      expect(screen.getByText("Weekly Active Users - Last 7 Weeks")).toBeInTheDocument();
    });

    // Find all MAU tab buttons
    const mauTabs = screen.getAllByText("MAU");
    fireEvent.click(mauTabs[0]);

    // Check MAU tab content
    await waitFor(() => {
      expect(screen.getByText("Monthly Active Users - Last 7 Months")).toBeInTheDocument();
    });
  });

  it("should display filter dropdown and allow tag selection", async () => {
    render(<UserAgentActivity {...defaultProps} />);

    // Wait for tags to load
    await waitFor(() => {
      expect(mockTagDistinctCall).toHaveBeenCalled();
    });

    // Check that filter label is present
    expect(screen.getByText("Filter by User Agents")).toBeInTheDocument();

    // One library paints the prompt as its own text node and the other leaves it on the input's
    // placeholder attribute, so either one means the user is being told what the filter does.
    const prompts =
      screen.queryAllByText("All User Agents").length + screen.queryAllByPlaceholderText("All User Agents").length;
    expect(prompts).toBeGreaterThan(0);
  });

  it("uses and reports a controlled tag selection", async () => {
    const onSelectedTagsChange = vi.fn();
    const selectedTags = ["User-Agent: Chrome/1.0"];

    render(
      <UserAgentActivity {...defaultProps} selectedTags={selectedTags} onSelectedTagsChange={onSelectedTagsChange} />,
    );

    await waitFor(() => {
      expect(mockTagDauCall).toHaveBeenCalledWith("test-token", expect.objectContaining({ tagFilters: selectedTags }));
    });
    fireEvent.click(await screen.findByRole("button", { name: "Clear user agent filter" }));

    expect(onSelectedTagsChange).toHaveBeenCalledWith([]);
  });

  it("keeps per-user pagination when controlled tags stay unchanged on parent rerender", async () => {
    const user = userEvent.setup();
    const selectedTags = ["User-Agent: Chrome/1.0"];
    const onSelectedTagsChange = vi.fn();
    const totalUsers = 120;
    const pageOfUsers = (page: number, pageSize: number) => {
      const start = (page - 1) * pageSize;
      const count = Math.max(0, Math.min(pageSize, totalUsers - start));
      return Array.from({ length: count }, (_, index) => ({
        user_id: `user-${start + index + 1}`,
        user_email: null,
        user_agent: "Chrome/1.0",
        successful_requests: 5,
        failed_requests: 0,
        total_requests: 5,
        total_tokens: 100,
        spend: 1,
      }));
    };
    mockPerUserAnalyticsCall.mockImplementation(async (_token, page = 1, pageSize = 50) => ({
      results: pageOfUsers(page, pageSize),
      total_count: totalUsers,
      page,
      page_size: pageSize,
      total_pages: Math.ceil(totalUsers / pageSize),
    }));
    const props = { ...defaultProps, selectedTags, onSelectedTagsChange };
    const { rerender } = render(<UserAgentActivity {...props} />);

    await waitFor(() => expect(mockTagDistinctCall).toHaveBeenCalled());
    await waitFor(() => expect(mockUserAgentSummaryCall).toHaveBeenCalled());
    await waitFor(() => expect(mockTagDauCall).toHaveBeenCalled());
    await waitFor(() => expect(mockTagWauCall).toHaveBeenCalled());
    await waitFor(() => expect(mockTagMauCall).toHaveBeenCalled());
    await user.click(screen.getByRole("radio", { name: "Per user" }));
    expect(await screen.findByText("user-1")).toBeInTheDocument();
    await user.click(screen.getByTestId("pagination-next"));
    expect(await screen.findByText("user-51")).toBeInTheDocument();
    expect(screen.getByTestId("pagination-range")).toHaveTextContent("Showing 51-100 of 120");

    const callsBeforeRerender = mockPerUserAnalyticsCall.mock.calls.length;
    rerender(<UserAgentActivity {...props} />);

    expect(mockPerUserAnalyticsCall).toHaveBeenCalledTimes(callsBeforeRerender);
    expect(screen.getByText("user-51")).toBeInTheDocument();
    expect(screen.getByTestId("pagination-range")).toHaveTextContent("Showing 51-100 of 120");
  });

  // Walks up from the panel's heading to the nearest ancestor that owns a chart, so the
  // assertions do not depend on how many wrappers the tab library puts around a panel.
  const chartForTitle = (title: string): HTMLElement => {
    let node: HTMLElement | null = screen.getByText(title);
    while (node && !node.querySelector('[data-slot="chart"]')) {
      node = node.parentElement;
    }
    const chart = node?.querySelector('[data-slot="chart"]') ?? null;
    expect(chart).not.toBeNull();
    return chart as HTMLElement;
  };

  const expectStackedTwoCategoryChart = (chart: HTMLElement, firstBucketLabel: string) => {
    expect(chart.querySelectorAll(".recharts-bar")).toHaveLength(2);

    const rectangles = Array.from(chart.querySelectorAll("path.recharts-rectangle"));
    const fills = new Set(rectangles.map((rect) => rect.getAttribute("fill")));
    // Stacked in the shared usage palette, so these charts match the Usage overview.
    expect(fills).toEqual(new Set([STACKED_USAGE_PALETTE[0], STACKED_USAGE_PALETTE[1]]));

    const xPositions = new Set(rectangles.map((rect) => rect.getAttribute("d")?.match(/^M\s*([\d.]+)/)?.[1]));
    expect(xPositions.size).toBe(1);

    expect(chart).toHaveTextContent(/Chrome\/1\.0/);
    expect(chart).toHaveTextContent(/Firefox\/2\.0/);
    expect(chart).toHaveTextContent(new RegExp(firstBucketLabel));

    const tickTexts = Array.from(chart.querySelectorAll(".recharts-cartesian-axis-tick-value")).map(
      (tick) => tick.textContent ?? "",
    );
    expect(tickTexts.some((tick) => /^\d+K$/.test(tick))).toBe(true);
  };

  it("keeps every tab panel mounted so switching tabs does not reset their state", async () => {
    render(<UserAgentActivity {...defaultProps} />);

    await waitFor(() => {
      expect(mockTagDauCall).toHaveBeenCalled();
    });

    // No tab has been clicked: the inactive DAU/WAU/MAU panels are mounted alongside the active one.
    expect(screen.getByText("Daily Active Users - Last 7 Days")).toBeInTheDocument();
    expect(screen.getByText("Weekly Active Users - Last 7 Weeks")).toBeInTheDocument();
    expect(screen.getByText("Monthly Active Users - Last 7 Months")).toBeInTheDocument();

    // And so is the second panel of the outer tab group.
    expect(screen.getByText("Per User Usage")).toBeInTheDocument();
  });

  it("renders the DAU chart stacked in the shared usage palette with abbreviated axis ticks", async () => {
    const firstBucketDate = new Date();
    firstBucketDate.setDate(firstBucketDate.getDate() - 6);
    const todayStr = new Date().toISOString().split("T")[0];
    mockTagDauCall.mockResolvedValue({
      results: [
        { tag: "User-Agent: Chrome/1.0", active_users: 4000, date: todayStr },
        { tag: "User-Agent: Firefox/2.0", active_users: 2600, date: todayStr },
      ],
    });

    render(<UserAgentActivity {...defaultProps} />);

    await waitFor(() => {
      expect(
        chartForTitle("Daily Active Users - Last 7 Days").querySelectorAll("path.recharts-rectangle"),
      ).toHaveLength(2);
    });

    expectStackedTwoCategoryChart(
      chartForTitle("Daily Active Users - Last 7 Days"),
      firstBucketDate.toISOString().split("T")[0],
    );
  });

  it("renders the WAU chart stacked with week buckets and abbreviated axis ticks", async () => {
    mockTagWauCall.mockResolvedValue({
      results: [
        { tag: "User-Agent: Chrome/1.0", active_users: 2000, date: "Week 3 (Jan 15)" },
        { tag: "User-Agent: Firefox/2.0", active_users: 1500, date: "Week 3 (Jan 15)" },
      ],
    });

    render(<UserAgentActivity {...defaultProps} />);

    await waitFor(() => {
      expect(
        chartForTitle("Weekly Active Users - Last 7 Weeks").querySelectorAll("path.recharts-rectangle"),
      ).toHaveLength(2);
    });

    expectStackedTwoCategoryChart(chartForTitle("Weekly Active Users - Last 7 Weeks"), "Week 1");
  });

  it("renders the MAU chart stacked with month buckets and abbreviated axis ticks", async () => {
    mockTagMauCall.mockResolvedValue({
      results: [
        { tag: "User-Agent: Chrome/1.0", active_users: 5000, date: "Feb 2026" },
        { tag: "User-Agent: Firefox/2.0", active_users: 3000, date: "Feb 2026" },
      ],
    });

    render(<UserAgentActivity {...defaultProps} />);

    await waitFor(() => {
      expect(
        chartForTitle("Monthly Active Users - Last 7 Months").querySelectorAll("path.recharts-rectangle"),
      ).toHaveLength(2);
    });

    expect(chartForTitle("Monthly Active Users - Last 7 Months")).toHaveTextContent("Feb 2026");
  });

  it("ranks the most active users with their email when one exists", async () => {
    mockLeaderboardCall.mockResolvedValue({
      results: [
        { user_id: "user-1", user_email: "one@example.com", request_count: 4000 },
        { user_id: "user-2", user_email: null, request_count: 900 },
      ],
      total_count: 2,
    });

    render(<UserAgentActivity {...defaultProps} />);

    expect(await screen.findByText("one@example.com")).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Top Active Users" })).toBeInTheDocument();
    // A user without an email is still identifiable, so the id stands in for it.
    expect(screen.getByText("user-2")).toBeInTheDocument();
    expect(screen.getByText("4K")).toBeInTheDocument();
  });

  it("says so when nobody has used the proxy in the window", async () => {
    render(<UserAgentActivity {...defaultProps} />);

    expect(await screen.findByText("No user activity in this period")).toBeInTheDocument();
  });

  it("narrows every analytics call to the self-hosted provider once the toggle is on", async () => {
    const user = userEvent.setup();
    render(<UserAgentActivity {...defaultProps} />);

    await waitFor(() => expect(mockTagDauCall).toHaveBeenCalled());
    mockTagDauCall.mockClear();
    mockTagWauCall.mockClear();
    mockTagMauCall.mockClear();
    mockUserAgentSummaryCall.mockClear();
    mockLeaderboardCall.mockClear();

    await user.click(screen.getByRole("switch", { name: "Self-hosted models only" }));

    await waitFor(() => expect(mockLeaderboardCall).toHaveBeenCalled());
    const expected = expect.objectContaining({ customLlmProvider: "hosted_vllm" });
    expect(mockTagDauCall).toHaveBeenCalledWith("test-token", expected);
    expect(mockTagWauCall).toHaveBeenCalledWith("test-token", expected);
    expect(mockTagMauCall).toHaveBeenCalledWith("test-token", 7, expected);
    expect(mockUserAgentSummaryCall).toHaveBeenCalledWith(
      "test-token",
      expect.any(Date),
      expect.any(Date),
      expected,
    );
    expect(mockLeaderboardCall).toHaveBeenCalledWith(expect.objectContaining({ customLlmProvider: "hosted_vllm" }));
  });

  it("filters the leaderboard to the users whose email or id matches the search", async () => {
    mockLeaderboardCall.mockResolvedValue({
      results: [
        { user_id: "user-1", user_email: "one@example.com", request_count: 30 },
        { user_id: "user-2", user_email: "two@example.com", request_count: 20 },
      ],
      total_count: 2,
    });

    render(<UserAgentActivity {...defaultProps} />);

    expect(await screen.findByText("one@example.com")).toBeInTheDocument();
    fireEvent.change(screen.getByRole("textbox", { name: "Search by email or user ID" }), {
      target: { value: "two@" },
    });

    expect(screen.queryByText("one@example.com")).not.toBeInTheDocument();
    expect(screen.getByText("two@example.com")).toBeInTheDocument();
  });

  it("says so when the search matches nobody", async () => {
    mockLeaderboardCall.mockResolvedValue({
      results: [{ user_id: "user-1", user_email: "one@example.com", request_count: 30 }],
      total_count: 1,
    });

    render(<UserAgentActivity {...defaultProps} />);

    await screen.findByText("one@example.com");
    fireEvent.change(screen.getByRole("textbox", { name: "Search by email or user ID" }), {
      target: { value: "nobody" },
    });

    expect(screen.getByText("No users match that search")).toBeInTheDocument();
  });

  it("pages the leaderboard and keeps ranking continuous across pages", async () => {
    mockLeaderboardCall.mockResolvedValue({
      results: Array.from({ length: 30 }, (_, index) => ({
        user_id: `user-${index + 1}`,
        user_email: `user-${index + 1}@example.com`,
        request_count: 100 - index,
      })),
      total_count: 30,
    });

    render(<UserAgentActivity {...defaultProps} />);

    await screen.findByText("user-1@example.com");
    // The default page size is 25, so the 26th user is on the next page and ranked 26th overall.
    expect(screen.queryByText("user-26@example.com")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /next/i }));

    expect(await screen.findByText("user-26@example.com")).toBeInTheDocument();
    const firstRowOfSecondPage = screen.getByText("user-26@example.com").closest("tr");
    expect(firstRowOfSecondPage).toHaveTextContent(/^26/);
  });

  it("returns to a page that still exists when a refetch returns fewer users", async () => {
    const manyUsers = Array.from({ length: 30 }, (_, index) => ({
      user_id: `user-${index + 1}`,
      user_email: `user-${index + 1}@example.com`,
      request_count: 100 - index,
    }));
    mockLeaderboardCall.mockResolvedValueOnce({ results: manyUsers, total_count: 30 });
    mockLeaderboardCall.mockResolvedValue({ results: manyUsers.slice(0, 2), total_count: 2 });
    const user = userEvent.setup();

    render(<UserAgentActivity {...defaultProps} />);

    await screen.findByText("user-1@example.com");
    await user.click(screen.getByRole("button", { name: /next/i }));
    await screen.findByText("user-26@example.com");

    // A new date range returns only two users, so the page the user was on no longer exists.
    await user.click(screen.getByRole("switch", { name: "Self-hosted models only" }));

    expect(await screen.findByText("user-1@example.com")).toBeInTheDocument();
    expect(screen.getByText("user-2@example.com")).toBeInTheDocument();
  });

  it("asks for the month count the user picks for the monthly chart", async () => {
    const user = userEvent.setup();
    render(<UserAgentActivity {...defaultProps} />);

    await waitFor(() => expect(mockTagMauCall).toHaveBeenCalled());
    mockTagMauCall.mockClear();

    await user.click(screen.getByRole("radio", { name: "MAU" }));
    await user.click(screen.getByRole("combobox", { name: "Months" }));
    await user.click(await screen.findByRole("option", { name: "Last 3 months" }));

    await waitFor(() => expect(mockTagMauCall).toHaveBeenCalledWith("test-token", 3, expect.anything()));
  });

  it("reports the active user count from the leaderboard total, not the rows on screen", async () => {
    mockLeaderboardCall.mockResolvedValue({
      results: Array.from({ length: 25 }, (_, index) => ({
        user_id: `user-${index + 1}`,
        user_email: `user-${index + 1}@example.com`,
        request_count: 10,
      })),
      total_count: 1370,
    });

    render(<UserAgentActivity {...defaultProps} />);

    expect(await screen.findByText("user-1@example.com")).toBeInTheDocument();
    // 1370 users active, abbreviated, with the exact count kept for the hover title.
    expect(screen.getByText("1K")).toHaveAttribute("title", "1370");
  });

  it("keeps reporting the range total when a search narrows the visible users", async () => {
    mockLeaderboardCall.mockResolvedValue({
      results: [
        { user_id: "user-1", user_email: "one@example.com", request_count: 30 },
        { user_id: "user-2", user_email: "two@example.com", request_count: 20 },
      ],
      total_count: 2,
    });

    render(<UserAgentActivity {...defaultProps} />);

    await screen.findByText("one@example.com");
    fireEvent.change(screen.getByRole("textbox", { name: "Search by email or user ID" }), {
      target: { value: "two@" },
    });

    // The stat describes the date range, so filtering the table must not shrink it.
    expect(screen.getByTitle("2")).toHaveTextContent("2");
  });

  it("shows unique users per period from the user-count endpoints", async () => {
    mockUserDauCall.mockResolvedValue({
      results: [
        { date: "2026-01-01", active_users: 11 },
        { date: "2026-01-02", active_users: 12 },
      ],
    });
    const user = userEvent.setup();

    render(<UserAgentActivity {...defaultProps} />);

    await waitFor(() => expect(mockUserDauCall).toHaveBeenCalled());
    await user.click(screen.getByRole("radio", { name: "Users" }));

    expect(await screen.findByText("Unique Users per Period")).toBeInTheDocument();
    expect(screen.getByText("Daily Unique Users - Last 7 Days")).toBeInTheDocument();
    expect(mockUserDauCall).toHaveBeenCalledWith("test-token", expect.objectContaining({ startDate: expect.anything() }));
    // The distinct-user monthly series follows the same month count the tag view asks for.
    expect(mockUserMauCall).toHaveBeenCalledWith("test-token", 7, expect.anything());
  });

  it("does not ask for the distinct-user series until the token is available", async () => {
    render(<UserAgentActivity {...defaultProps} accessToken={null} />);

    expect(mockUserDauCall).not.toHaveBeenCalled();
    expect(mockUserWauCall).not.toHaveBeenCalled();
    expect(mockUserMauCall).not.toHaveBeenCalled();
  });

  it("asks for the distinct-user monthly series with the month count the user picks", async () => {
    const user = userEvent.setup();
    render(<UserAgentActivity {...defaultProps} />);

    await waitFor(() => expect(mockUserMauCall).toHaveBeenCalledWith("test-token", 7, expect.anything()));
    await user.click(screen.getByRole("radio", { name: "Users" }));
    await user.click(screen.getByRole("radio", { name: "MAU" }));
    mockUserMauCall.mockClear();
    await user.click(screen.getByRole("combobox", { name: "Months" }));
    await user.click(await screen.findByRole("option", { name: "Last 3 months" }));

    await waitFor(() => expect(mockUserMauCall).toHaveBeenCalledWith("test-token", 3, expect.anything()));
  });

  it("scopes every activity request to the selected team", async () => {
    render(<UserAgentActivity {...defaultProps} teamId="team-a" />);

    await waitFor(() => {
      expect(mockTagDauCall).toHaveBeenCalledWith("test-token", expect.objectContaining({ teamId: "team-a" }));
      expect(mockTagWauCall).toHaveBeenCalledWith("test-token", expect.objectContaining({ teamId: "team-a" }));
      expect(mockTagMauCall).toHaveBeenCalledWith("test-token", expect.anything(), expect.objectContaining({ teamId: "team-a" }));
      expect(mockUserAgentSummaryCall).toHaveBeenCalledWith(
        "test-token",
        expect.anything(),
        expect.anything(),
        expect.objectContaining({ teamId: "team-a" }),
      );
      expect(mockLeaderboardCall).toHaveBeenCalledWith(expect.objectContaining({ teamId: "team-a" }));
      expect(mockUserDauCall).toHaveBeenCalledWith("test-token", expect.objectContaining({ teamId: "team-a" }));
      expect(mockUserWauCall).toHaveBeenCalledWith("test-token", expect.objectContaining({ teamId: "team-a" }));
      expect(mockUserMauCall).toHaveBeenCalledWith("test-token", 7, expect.objectContaining({ teamId: "team-a" }));
    });
  });

  it("refetches every activity request when the team changes", async () => {
    const { rerender } = render(<UserAgentActivity {...defaultProps} teamId="team-a" />);
    await waitFor(() => expect(mockTagDauCall).toHaveBeenCalledWith("test-token", expect.objectContaining({ teamId: "team-a" })));
    mockTagDauCall.mockClear();
    mockLeaderboardCall.mockClear();
    mockUserDauCall.mockClear();

    rerender(<UserAgentActivity {...defaultProps} teamId="team-b" />);

    await waitFor(() => expect(mockTagDauCall).toHaveBeenCalledWith("test-token", expect.objectContaining({ teamId: "team-b" })));
    expect(mockLeaderboardCall).toHaveBeenCalledWith(expect.objectContaining({ teamId: "team-b" }));
    expect(mockUserDauCall).toHaveBeenCalledWith("test-token", expect.objectContaining({ teamId: "team-b" }));
  });

  it("sends no team at all when no team is selected", async () => {
    render(<UserAgentActivity {...defaultProps} />);

    await waitFor(() => expect(mockTagDauCall).toHaveBeenCalled());
    const filters = mockTagDauCall.mock.calls[0][1];
    expect(filters?.teamId).toBeUndefined();
  });
});
