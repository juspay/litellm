"use client";

import { useDisableShowNewBadge } from "@/app/(dashboard)/hooks/useDisableShowNewBadge";
import { Badge } from "@/components/ui/badge";
import { BarChart3 } from "lucide-react";
import { useTranslation } from "react-i18next";
import { all_admin_roles, internalUserRoles } from "../../utils/roles";
import type { MenuItem } from "../LeftNav";

function AnalyticsNavLabel() {
  const { t } = useTranslation();
  const disableShowNewBadge = useDisableShowNewBadge();
  return (
    <span className="flex items-center gap-2">
      <span>{t("shell.nav.items.analytics")}</span>
      {!disableShowNewBadge && <Badge>{t("shell.nav.items.new")}</Badge>}
    </span>
  );
}

export const analyticsMenuItem: MenuItem = {
  key: "analytics",
  page: "analytics",
  icon: <BarChart3 strokeWidth={1.75} />,
  roles: [...all_admin_roles, ...internalUserRoles],
  label: <AnalyticsNavLabel />,
};
