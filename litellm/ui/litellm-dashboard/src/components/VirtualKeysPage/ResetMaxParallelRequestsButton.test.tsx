import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { renderWithProviders } from "../../../tests/test-utils";
import { toast } from "@/lib/toast";
import { resetMaxParallelRequestsCall } from "../networking";
import { ResetMaxParallelRequestsButton } from "./ResetMaxParallelRequestsButton";

vi.mock("../networking", () => ({ resetMaxParallelRequestsCall: vi.fn() }));
vi.mock("@/lib/toast", () => ({ toast: { success: vi.fn(), warning: vi.fn(), fromError: vi.fn() } }));

const renderButton = () =>
  renderWithProviders(
    <ResetMaxParallelRequestsButton accessToken="admin-token" token="hashed-key" keyName="prod-key" />,
  );

const confirmReset = async () => {
  const user = userEvent.setup();
  await user.click(screen.getByRole("button", { name: "Reset max parallel requests for prod-key" }));
  await user.click(await screen.findByRole("button", { name: "Reset" }));
};

describe("ResetMaxParallelRequestsButton", () => {
  beforeEach(() => {
    vi.mocked(resetMaxParallelRequestsCall).mockReset();
    vi.mocked(toast.success).mockReset();
    vi.mocked(toast.warning).mockReset();
    vi.mocked(toast.fromError).mockReset();
  });

  it("resets nothing until the admin confirms", async () => {
    const user = userEvent.setup();
    renderButton();

    await user.click(screen.getByRole("button", { name: "Reset max parallel requests for prod-key" }));
    await user.click(await screen.findByRole("button", { name: "Cancel" }));

    expect(resetMaxParallelRequestsCall).not.toHaveBeenCalled();
  });

  it("resets the key's hashed token and says the key is unblocked", async () => {
    vi.mocked(resetMaxParallelRequestsCall).mockResolvedValue({
      api_key: "hashed-key",
      deleted_keys: ["{api_key:hashed-key}:max_parallel_requests"],
      redis_available: true,
    });
    renderButton();

    await confirmReset();

    await waitFor(() =>
      expect(toast.success).toHaveBeenCalledWith("Max parallel requests reset for prod-key. The key is unblocked."),
    );
    expect(resetMaxParallelRequestsCall).toHaveBeenCalledWith("admin-token", "hashed-key");
  });

  it("warns when the proxy has no Redis to reset", async () => {
    vi.mocked(resetMaxParallelRequestsCall).mockResolvedValue({
      api_key: "hashed-key",
      deleted_keys: [],
      redis_available: false,
    });
    renderButton();

    await confirmReset();

    await waitFor(() =>
      expect(toast.warning).toHaveBeenCalledWith("The proxy has no Redis, so there was no shared count to reset."),
    );
    expect(toast.success).not.toHaveBeenCalled();
  });

  it("shows the server's error when the reset fails", async () => {
    const failure = new Error("Only proxy admins can reset a key's max_parallel_requests state.");
    vi.mocked(resetMaxParallelRequestsCall).mockRejectedValue(failure);
    renderButton();

    await confirmReset();

    await waitFor(() => expect(toast.fromError).toHaveBeenCalledWith(failure));
  });
});
