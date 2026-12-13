from collections.abc import Callable
from dataclasses import dataclass
from time import monotonic
from typing import Any

from backend.workflows.schema import Node, Step, Workflow


class WorkflowError(Exception):
    """An application-defined code safe to return to an API client."""


@dataclass(frozen=True)
class NodeType:
    input_type: type
    output_type: type
    run: Callable[[Any, Any, Node], Any]
    config_keys: frozenset[str] = frozenset()


class Skipped:
    def __init__(self, value, reason):
        self.value = value
        self.reason = reason


class Registry:
    def __init__(self):
        self.types: dict[str, NodeType] = {}

    def register(self, name: str, node: NodeType):
        if name in self.types:
            raise WorkflowError("duplicate_node_type")
        self.types[name] = node

    def validate(self, workflow: Workflow, starts: set[str], finishes: set[str]) -> list[Node]:
        nodes = {node.id: node for node in workflow.nodes}
        if len(nodes) != len(workflow.nodes):
            raise WorkflowError("duplicate_node_id")
        children: dict[str | None, Node] = {}
        for node in workflow.nodes:
            definition = self.types.get(node.type)
            if definition is None:
                raise WorkflowError("unknown_node_type")
            if node.config.keys() - definition.config_keys:
                raise WorkflowError("invalid_node_configuration")
            if node.depends_on is not None and node.depends_on not in nodes:
                raise WorkflowError("unknown_dependency")
            if node.depends_on in children:
                raise WorkflowError("branching_not_supported")
            children[node.depends_on] = node
        if None not in children:
            raise WorkflowError("cycle")
        ordered = []
        cursor = children[None]
        while cursor is not None and len(ordered) < len(nodes):
            ordered.append(cursor)
            cursor = children.get(cursor.id)
        if len(ordered) != len(nodes) or cursor is not None:
            raise WorkflowError("cycle")
        for previous, current in zip(ordered, ordered[1:]):
            if self.types[previous.type].output_type is not self.types[current.type].input_type:
                raise WorkflowError("incompatible_node_types")
        types = {node.type for node in ordered}
        if len(types) != len(ordered) or ordered[0].type not in starts or ordered[-1].type not in finishes:
            raise WorkflowError("unsupported_workflow")
        return ordered

    def execute(self, order, value, context, checkpoint, save_step):
        for node in order:
            checkpoint()
            record = self.types[node.type]
            began = monotonic()
            save_step(Step(id=node.id, type=node.type, name=node.name, status="running"))
            try:
                if not isinstance(value, record.input_type):
                    raise WorkflowError("invalid_node_input")
                value = record.run(value, context, node)
                skipped = value.reason if isinstance(value, Skipped) else None
                if isinstance(value, Skipped):
                    value = value.value
                if not isinstance(value, record.output_type):
                    raise WorkflowError("invalid_node_output")
                checkpoint()
            except Exception as error:
                code = str(error) if isinstance(error, WorkflowError) else "step_failed"
                save_step(Step(id=node.id, type=node.type, name=node.name,
                               status="skipped" if code == "cancelled" else "failed",
                               duration_ms=round((monotonic() - began) * 1000), error=code))
                raise WorkflowError(code) from None
            save_step(Step(id=node.id, type=node.type, name=node.name,
                           status="skipped" if skipped else "completed",
                           duration_ms=round((monotonic() - began) * 1000), note=skipped))
        return value
