import { Form, Radio, Select } from "antd";
import React from "react";
import { EFFORT_SUGGESTIONS } from "./thinking_effort";

interface ThinkingEffortFieldsProps {
  required: boolean;
}

const ThinkingEffortFields: React.FC<ThinkingEffortFieldsProps> = ({ required }) => {
  const form = Form.useFormInstance();
  const supportsThinking = Form.useWatch("supports_thinking", form);
  const options: string[] = Form.useWatch("thinking_effort_options", form) ?? [];

  return (
    <>
      <Form.Item
        label="Supports Thinking"
        name="supports_thinking"
        className="mb-4"
        tooltip="Choose No for a non-thinking model: LiteLLM then sends it no thinking effort."
        rules={[{ required, message: "Choose whether this model supports thinking" }]}
      >
        <Radio.Group
          options={[
            { value: true, label: "Yes" },
            { value: false, label: "No" },
          ]}
        />
      </Form.Item>
      {supportsThinking === true && (
        <>
          <Form.Item
            label="Thinking Effort Options"
            name="thinking_effort_options"
            className="mb-4"
            tooltip="Every effort value the model accepts, from its model card or chat template. Include none only if thinking can be turned off."
            rules={[{ required: true, type: "array", min: 1, message: "Add at least one effort option" }]}
          >
            <Select
              mode="tags"
              placeholder="Select, or type your own and press Enter"
              options={[
                {
                  label: "Common values",
                  options: EFFORT_SUGGESTIONS.map((effort) => ({ value: effort, label: effort })),
                },
              ]}
              popupRender={(menu) => (
                <>
                  {menu}
                  <div className="border-t border-gray-200 px-3 py-2 text-xs text-gray-500">
                    Not in the list? Type the value your model accepts and press Enter.
                  </div>
                </>
              )}
            />
          </Form.Item>
          <Form.Item
            label="Default Thinking Effort"
            name="default_thinking_effort"
            className="mb-4"
            dependencies={["thinking_effort_options"]}
            tooltip="Sent when a client asks for an effort this model does not accept."
            rules={[
              { required: true, message: "Default thinking effort is required" },
              {
                validator: (_, value) =>
                  !value || options.includes(value)
                    ? Promise.resolve()
                    : Promise.reject(new Error("Default must be one of the options")),
              },
            ]}
          >
            <Select
              placeholder="Select the default"
              options={options.map((effort) => ({ value: effort, label: effort }))}
            />
          </Form.Item>
        </>
      )}
    </>
  );
};

export default ThinkingEffortFields;
