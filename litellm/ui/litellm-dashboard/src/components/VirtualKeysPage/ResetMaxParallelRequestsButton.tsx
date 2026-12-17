import { useMutation } from "@tanstack/react-query";
import type { ColumnDef } from "@tanstack/react-table";
import type { TFunction } from "i18next";
import { RotateCcw } from "lucide-react";
import { useTranslation } from "react-i18next";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
  AlertDialogTrigger,
} from "@/components/ui/alert-dialog";
import { Button } from "@/components/ui/button";
import { toast } from "@/lib/toast";
import type { KeyResponse } from "../key_team_helpers/key_list";
import { resetMaxParallelRequestsCall } from "../networking";

interface ResetMaxParallelRequestsButtonProps {
  accessToken: string;
  token: string;
  keyName: string;
}

export function ResetMaxParallelRequestsButton({ accessToken, token, keyName }: ResetMaxParallelRequestsButtonProps) {
  const { t } = useTranslation();
  const reset = useMutation({
    mutationFn: () => resetMaxParallelRequestsCall(accessToken, token),
    onSuccess: (result) => {
      if (result.redis_available) {
        toast.success(t("apiKeys.resetMaxParallelRequests.success", { name: keyName }));
      } else {
        toast.warning(t("apiKeys.resetMaxParallelRequests.noRedis"));
      }
    },
    onError: (error) => toast.fromError(error),
  });

  return (
    <AlertDialog>
      <AlertDialogTrigger
        render={
          <Button
            type="button"
            size="sm"
            variant="outline"
            disabled={reset.isPending}
            aria-label={t("apiKeys.resetMaxParallelRequests.buttonLabel", { name: keyName })}
          />
        }
      >
        <RotateCcw data-icon="inline-start" />
        {t("apiKeys.resetMaxParallelRequests.button")}
      </AlertDialogTrigger>
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>{t("apiKeys.resetMaxParallelRequests.title", { name: keyName })}</AlertDialogTitle>
          <AlertDialogDescription>{t("apiKeys.resetMaxParallelRequests.description")}</AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel>{t("apiKeys.resetMaxParallelRequests.cancel")}</AlertDialogCancel>
          <AlertDialogAction variant="destructive" onClick={() => reset.mutate()}>
            {t("apiKeys.resetMaxParallelRequests.confirm")}
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
}

/** The Reset MPR column proxy admins see. Only a key with a max_parallel_requests limit gets the button. */
export const resetMaxParallelRequestsColumn = (accessToken: string, t: TFunction): ColumnDef<KeyResponse> => ({
  id: "reset_max_parallel_requests",
  meta: { title: t("apiKeys.resetMaxParallelRequests.column") },
  header: t("apiKeys.resetMaxParallelRequests.column"),
  size: 120,
  enableSorting: false,
  cell: ({ row }) =>
    row.original.max_parallel_requests == null || !row.original.token ? null : (
      <ResetMaxParallelRequestsButton
        accessToken={accessToken}
        token={row.original.token}
        keyName={row.original.key_alias || row.original.token}
      />
    ),
});
