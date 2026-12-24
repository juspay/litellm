import { Trash2 } from "lucide-react";
import React, { useState } from "react";
import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import { DeletableGuardrail, GuardrailDeleteModal } from "./GuardrailDeleteModal";

interface GuardrailSettingsActionsProps {
  guardrail: DeletableGuardrail & { guardrail_definition_location?: string };
  isEditing: boolean;
  onEdit: () => void;
  accessToken: string | null;
  onDeleted: () => void;
}

export function GuardrailSettingsActions({
  guardrail,
  isEditing,
  onEdit,
  accessToken,
  onDeleted,
}: GuardrailSettingsActionsProps) {
  const { t } = useTranslation();
  const [isModalOpen, setIsModalOpen] = useState(false);

  if (isEditing || guardrail.guardrail_definition_location === "config") return null;

  return (
    <>
      <Button variant="outline" onClick={onEdit}>
        {t("guardrails.settingsActions.editSettings")}
      </Button>
      <Button variant="destructive" onClick={() => setIsModalOpen(true)}>
        <Trash2 />
        {t("guardrails.settingsActions.delete")}
      </Button>
      <GuardrailDeleteModal
        guardrail={isModalOpen ? guardrail : null}
        accessToken={accessToken}
        onClose={() => setIsModalOpen(false)}
        onDeleted={onDeleted}
      />
    </>
  );
}
