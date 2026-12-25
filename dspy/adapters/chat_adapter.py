import re
import textwrap
from typing import Any, NamedTuple

from pydantic.fields import FieldInfo

from dspy.adapters.base import Adapter, prompt_to_openai_messages
from dspy.adapters.types.tool import ToolCalls
from dspy.adapters.utils import (
    _complete_fields,
    format_field_value,
    get_annotation_name,
    get_field_description_string,
    parse_value,
    translate_field_type,
)
from dspy.clients.base_lm import BaseLM
from dspy.clients.call_context import adapter_fallback_scope
from dspy.signatures.signature import Signature
from dspy.utils.callback import BaseCallback
from dspy.utils.exceptions import AdapterParseError

field_header_pattern = re.compile(r"\[\[ ## (\w+) ##\s*\]\]")
line_ending_header_pattern = re.compile(field_header_pattern.pattern + r"\s*$")


class FieldInfoWithName(NamedTuple):
    name: str
    info: FieldInfo


def _type_info(field: FieldInfo) -> str:
    if field.annotation == ToolCalls:
        return ' (must be a JSON object like {"tool_calls": [{"name": "...", "args": {...}}]})'
    if field.annotation is str:
        return ""
    return f" (must be formatted as a valid Python {get_annotation_name(field.annotation)})"


def _has_output_fields(fields: dict[FieldInfoWithName, Any]) -> bool:
    return any((field.info.json_schema_extra or {}).get("__dspy_field_type") == "output" for field in fields)


class _StreamBoundary(NamedTuple):
    start_identifier: str
    end_identifier: re.Pattern[str] | None
    end_pattern_prefixes: tuple[str, ...]
    end_pattern_contains: str


class ChatAdapter(Adapter):
    """Formats and parses fields using `[[ ## field_name ## ]]` markers.

    The ChatAdapter formats DSPy signatures into a format compatible with most language models.
    It uses delimiter patterns like `[[ ## field_name ## ]]` to clearly separate input and output fields in
    the message content.

    Key features:
        - Structures inputs and outputs using field header markers for clear field delineation.
        - Provides automatic fallback to JSONAdapter if the chat format fails.
    """

    def __init__(
        self,
        callbacks: list[BaseCallback] | None = None,
        use_native_function_calling: bool = False,
        native_response_types: list[type[type]] | None = None,
        use_json_adapter_fallback: bool = True,
        parallel_tool_calls: bool | None = None,
    ):
        """
        Args:
            callbacks: List of callback functions to execute during adapter methods.
            use_native_function_calling: Whether to enable native function calling capabilities.
            native_response_types: List of output field types handled by native LM features.
            use_json_adapter_fallback: Whether to try JSONAdapter after an AdapterParseError.
                Only invalid model output can trigger this extra call, and never after visible stream output.
                Configuration errors, engine failures and programming bugs propagate. Defaults to True.
            parallel_tool_calls: Whether to request provider-side parallel tool-call generation when native function
                calling is active. If None, the adapter does not set the provider option.
        """
        super().__init__(
            callbacks=callbacks,
            use_native_function_calling=use_native_function_calling,
            parallel_tool_calls=parallel_tool_calls,
            native_response_types=native_response_types,
        )
        self.use_json_adapter_fallback = use_json_adapter_fallback

    @staticmethod
    def _stream_boundary(field_name: str) -> _StreamBoundary:
        # Streaming detection requires exact spacing, unlike field_header_pattern used when flushing.
        return _StreamBoundary(
            f"[[ ## {field_name} ## ]]",
            re.compile(r"\[\[ ## (\w+) ## \]\]"),
            ("[", "[[", "[[ ", "[[ #", "[[ ##"),
            "[[ ##",
        )

    def _make_json_adapter_fallback(self):
        from dspy.adapters.json_adapter import JSONAdapter

        return JSONAdapter(
            use_native_function_calling=self.use_native_function_calling,
            parallel_tool_calls=self.parallel_tool_calls,
        )

    def __call__(
        self,
        lm: BaseLM,
        lm_kwargs: dict[str, Any],
        signature: type[Signature],
        demos: list[dict[str, Any]],
        inputs: dict[str, Any],
    ) -> list[dict[str, Any]]:
        with adapter_fallback_scope() as progress:
            try:
                return super().__call__(lm, lm_kwargs, signature, demos, inputs)
            except AdapterParseError:
                from dspy.adapters.json_adapter import JSONAdapter

                if progress.emitted or isinstance(self, JSONAdapter) or not self.use_json_adapter_fallback:
                    raise
                return self._make_json_adapter_fallback()(lm, lm_kwargs, signature, demos, inputs)

    async def acall(
        self,
        lm: BaseLM,
        lm_kwargs: dict[str, Any],
        signature: type[Signature],
        demos: list[dict[str, Any]],
        inputs: dict[str, Any],
    ) -> list[dict[str, Any]]:
        with adapter_fallback_scope() as progress:
            try:
                return await super().acall(lm, lm_kwargs, signature, demos, inputs)
            except AdapterParseError:
                from dspy.adapters.json_adapter import JSONAdapter

                if progress.emitted or isinstance(self, JSONAdapter) or not self.use_json_adapter_fallback:
                    raise
                return await self._make_json_adapter_fallback().acall(lm, lm_kwargs, signature, demos, inputs)

    def format_field_description(self, signature: type[Signature]) -> str:
        return (
            f"Your input fields are:\n{get_field_description_string(signature.input_fields)}\n"
            f"Your output fields are:\n{get_field_description_string(signature.output_fields)}"
        )

    def format_field_structure(self, signature: type[Signature]) -> str:
        """
        `ChatAdapter` requires input and output fields to be in their own sections, with section header using markers
        `[[ ## field_name ## ]]`. An arbitrary field `completed` ([[ ## completed ## ]]) is added to the end of the
        output fields section to indicate the end of the output fields.
        """
        parts = []
        parts.append("All interactions will be structured in the following way, with the appropriate values filled in.")

        def format_signature_fields_for_instructions(fields: dict[str, FieldInfo]):
            return self.format_field_with_value(
                fields_with_values={
                    FieldInfoWithName(name=field_name, info=field_info): translate_field_type(field_name, field_info)
                    for field_name, field_info in fields.items()
                },
            )

        parts.append(format_signature_fields_for_instructions(signature.input_fields))
        parts.append(format_signature_fields_for_instructions(signature.output_fields))
        parts.append("[[ ## completed ## ]]\n")
        return "\n\n".join(parts).strip()

    def format_task_description(self, signature: type[Signature]) -> str:
        instructions = textwrap.dedent(signature.instructions)
        objective = ("\n" + " " * 8).join([""] + instructions.splitlines())
        return f"In adhering to this structure, your objective is: {objective}"

    def format_user_message_content(
        self,
        signature: type[Signature],
        inputs: dict[str, Any],
        prefix: str = "",
        suffix: str = "",
        main_request: bool = False,
    ) -> str:
        messages = [prefix]
        for k, v in signature.input_fields.items():
            if k in inputs:
                value = inputs.get(k)
                formatted_field_value = format_field_value(field_info=v, value=value)
                messages.append(f"[[ ## {k} ## ]]\n{formatted_field_value}")

        if main_request:
            output_requirements = self.user_message_output_requirements(signature)
            if output_requirements is not None:
                messages.append(output_requirements)

        messages.append(suffix)
        return "\n\n".join(messages).strip()

    def user_message_output_requirements(self, signature: type[Signature]) -> str:
        """Returns a simplified format reminder for the language model.

        In chat-based interactions, language models may lose track of the required output format
        as the conversation context grows longer. This method generates a concise reminder of
        the expected output structure that can be included in user messages.

        Args:
            signature (Type[Signature]): The DSPy signature defining the expected input/output fields.

        Returns:
            str: A simplified description of the required output format.

        Note:
            This is a more lightweight version of `format_field_structure` specifically designed
            for inline reminders within chat messages.
        """

        message = "Respond with the corresponding output fields, starting with the field "
        message += ", then ".join(f"`[[ ## {f} ## ]]`{_type_info(v)}" for f, v in signature.output_fields.items())
        message += ", and then ending with the marker for `[[ ## completed ## ]]`."
        return message

    def format_assistant_message_content(
        self,
        signature: type[Signature],
        outputs: dict[str, Any],
        missing_field_message=None,
    ) -> str:
        assistant_message_content = self.format_field_with_value(
            {
                FieldInfoWithName(name=k, info=v): outputs.get(k, missing_field_message)
                for k, v in signature.output_fields.items()
            },
        )
        assistant_message_content += "\n\n[[ ## completed ## ]]\n"
        return assistant_message_content

    def _parse_sections_line_start(self, signature: type[Signature], completion: str) -> list[tuple[str | None, str]]:
        """Split the completion into (header, value) sections at line-start markers.

        Precise: a marker is only recognized as a field boundary when it starts
        its own (stripped) line, so marker-like text inside a field's own value
        is correctly left alone.
        """
        sections: list[tuple[str | None, list[str]]] = [(None, [])]
        for line in completion.splitlines():
            match = field_header_pattern.match(line.strip())
            if not match and line.rstrip().endswith("]]"):
                # A header that ends a line after content (`...}[[ ## completed ## ]]`) starts a line of its own, where
                # it names an output field or the completion marker. A header in the middle of a line stays in the value.
                found = line_ending_header_pattern.search(line)
                if found and (found.group(1) in signature.output_fields or found.group(1) == "completed"):
                    sections[-1][1].append(line[: found.start()])
                    line = line[found.start() :]
                    match = field_header_pattern.match(line.strip())
            if match:
                header = match.group(1)
                remaining_content = line[match.end() :].strip()
                sections.append((header, [remaining_content] if remaining_content else []))
            else:
                sections[-1][1].append(line)
        return [(k, "\n".join(v).strip()) for k, v in sections]

    def _parse_sections_anywhere(self, completion: str) -> list[tuple[str | None, str]]:
        """Split the completion at markers wherever they occur, even mid-line.

        Fallback for compact responses that omit newlines between fields (#8901,
        #8379). Riskier than the line-start pass because it can split on a
        marker-like substring inside a value, so it is only used when the
        line-start pass leaves an output field unfilled.
        """
        matches = list(field_header_pattern.finditer(completion))
        sections: list[tuple[str | None, str]] = []
        for i, match in enumerate(matches):
            content_start = match.end()
            content_end = matches[i + 1].start() if i + 1 < len(matches) else len(completion)
            sections.append((match.group(1), completion[content_start:content_end].strip()))
        return sections

    def _build_fields(self, signature, completion, sections):
        """Build output fields from parsed sections. Returns (fields, error_or_None)."""
        fields = {}
        for k, v in sections:
            if (k not in fields) and (k in signature.output_fields):
                try:
                    fields[k] = parse_value(v, signature.output_fields[k].annotation)
                except ValueError as e:
                    return fields, AdapterParseError(
                        adapter_name="ChatAdapter",
                        signature=signature,
                        lm_response=completion,
                        message=f"Failed to parse field {k} with value {v} from the LM response. Error message: {e}",
                    )
        return fields, None

    def parse(self, signature: type[Signature], completion: str) -> dict[str, Any]:
        # The `completed` sentinel marks the end of the output section and is
        # never part of a field value. Drop a clean trailing sentinel (only
        # whitespace after it) up front so it is not glued onto the last field's
        # value in a compact response. A `completed` that appears earlier (inside
        # a value) is deliberately left in place so it trips the fallback gate.
        sentinel = line_ending_header_pattern.search(completion)
        if sentinel and sentinel.group(1) == "completed":
            completion = completion[: sentinel.start()]

        # Prefer strict line-start parsing: it is precise and correctly ignores
        # marker-like text a field may emit in its own value.
        fields, error = self._build_fields(
            signature, completion, self._parse_sections_line_start(signature, completion)
        )
        if error is not None:
            raise error
        # Optional output fields (a default, a default factory, or a None-admitting
        # annotation) are filled in signature order before completeness is judged,
        # so a response that legitimately omits them is complete (#10148).
        fields = _complete_fields(signature.output_fields, fields)
        if fields.keys() == signature.output_fields.keys():
            return fields

        missing_fields_error = AdapterParseError(
            adapter_name="ChatAdapter",
            signature=signature,
            lm_response=completion,
            parsed_result=fields,
        )

        # The strict pass left an output field unfilled. Some models emit
        # compact responses without newlines between fields, so a marker can
        # appear mid-line and be missed above (#8901, #8379). Rescanning the
        # whole completion is only safe when every marker is an unambiguous
        # structural boundary: the markers must be EXACTLY the output fields,
        # each once. Any other marker (a mention of an input-field name, a stray
        # `completed`, or a duplicate output marker) inside a value would create
        # a spurious boundary that silently truncates or reassigns a field, so
        # we keep the safe behavior and raise instead (matching the pre-existing
        # parser).
        # NOTE: a single mid-value mention of a genuinely-omitted output field
        # is still indistinguishable from a real inline marker; that rare,
        # already-malformed case is accepted as a limitation.
        marker_names = [match.group(1) for match in field_header_pattern.finditer(completion)]
        if sorted(marker_names) != sorted(signature.output_fields):
            raise missing_fields_error

        fields, error = self._build_fields(signature, completion, self._parse_sections_anywhere(completion))
        if error is not None:
            raise error
        fields = _complete_fields(signature.output_fields, fields)
        if fields.keys() != signature.output_fields.keys():
            raise missing_fields_error

        return fields

    def format_field_with_value(self, fields_with_values: dict[FieldInfoWithName, Any]) -> str:
        """
        Formats the values of the specified fields according to the field's DSPy type (input or output),
        annotation (e.g. str, int, etc.), and the type of the value itself. Joins the formatted values
        into a single string, which is a multiline string if there are multiple fields.

        Args:
            fields_with_values: A dictionary mapping information about a field to its corresponding
                value.

        Returns:
            The joined formatted values of the fields, represented as a string
        """
        output = []
        for field, field_value in fields_with_values.items():
            formatted_field_value = format_field_value(field_info=field.info, value=field_value)
            output.append(f"[[ ## {field.name} ## ]]\n{formatted_field_value}")

        return "\n\n".join(output).strip()

    def format_finetune_data(
        self,
        signature: type[Signature],
        demos: list[dict[str, Any]],
        inputs: dict[str, Any],
        outputs: dict[str, Any],
    ) -> dict[str, list[Any]]:
        """
        Format the call data into finetuning data according to the OpenAI API specifications.

        Fine-tuning files are a provider format: the rendered prompt is written as OpenAI chat messages (each a
        dictionary with "role" and "content"), followed by the assistant answer, wrapped in a "messages" key.
        """
        prompt = self.format(signature=signature, demos=demos, inputs=inputs)
        assistant_message_content = self.format_assistant_message_content(  # returns a string, without the role
            signature=signature, outputs=outputs
        )
        messages = prompt_to_openai_messages(prompt) + [{"role": "assistant", "content": assistant_message_content}]
        return {"messages": messages}
