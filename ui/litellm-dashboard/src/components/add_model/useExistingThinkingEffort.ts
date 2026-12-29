import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import type { FormInstance } from "antd";
import { Form } from "antd";
import { useEffect, useState } from "react";
import { modelInfoCall } from "../networking";
import { thinkingEffortToFormValues } from "./thinking_effort";

const LOOKUP_DELAY_MS = 400;

interface ListedModel {
  model_name: string;
  model_info?: {
    team_id?: string | null;
    thinking_effort_options?: string[] | null;
    default_thinking_effort?: string | null;
  };
}

export const useExistingThinkingEffort = (form: FormInstance): string | null => {
  const { accessToken, userId, userRole } = useAuthorized();
  const mappings: { public_name?: string }[] | undefined = Form.useWatch("model_mappings", form);
  const teamId: string | undefined = Form.useWatch("team_id", form);
  const [existingName, setExistingName] = useState<string | null>(null);
  const publicName = mappings?.[0]?.public_name?.trim() ?? "";

  useEffect(() => {
    if (!accessToken || !userId || !userRole || !publicName) return;
    let cancelled = false;
    const timer = setTimeout(async () => {
      try {
        const response = await modelInfoCall(accessToken, userId, userRole, 1, 50, publicName);
        const match = (response?.data ?? []).find(
          (model: ListedModel) =>
            model.model_name === publicName &&
            (model.model_info?.team_id ?? undefined) === (teamId || undefined) &&
            Array.isArray(model.model_info?.thinking_effort_options),
        );
        if (cancelled || !match) return;
        form.setFieldsValue(thinkingEffortToFormValues(match.model_info));
        setExistingName(publicName);
      } catch {
        return;
      }
    }, LOOKUP_DELAY_MS);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [accessToken, userId, userRole, publicName, teamId, form]);

  return publicName && existingName === publicName ? existingName : null;
};
