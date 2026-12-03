"""One A2UI surface's processed state for the terminal renderer.

`a2ui-core` owns the protocol: this wraps its `MessageProcessor`, the surface it
created, and the `DataContext` that resolves bindings and dispatches actions.
The renderer (`render.py`) maps components to Textual widgets; nothing here
knows about widgets, and nothing here re-implements a path or an expression.
"""

from __future__ import annotations

from typing import Any

from a2ui.core.common.events import Subscription
from a2ui.core.exceptions import A2uiError
from a2ui.core.processing.message_processor import (
    MessageProcessor,
    MessageProcessorOptions,
)
from a2ui.core.resolution.data_context import DataContext
from a2ui.core.validation import STRICT_VALIDATION

from slife2.libs.a2ui import load_catalog
from slife2.libs.a2ui.validate import surface_error_text


class SurfaceRenderError(RuntimeError):
    """A surface this build cannot process — a text fallback, not a crash."""


class SurfaceState:
    """The message processor, the surface, and the binding context for one screen."""

    def __init__(self, payload: dict[str, Any], catalog_setting: str = "terminal"):
        messages = payload.get("messages")
        surface_id = payload.get("surfaceId")
        if not isinstance(messages, list) or not isinstance(surface_id, str):
            raise SurfaceRenderError("the surface payload has no messages/surfaceId")
        try:
            self.catalog = load_catalog(catalog_setting)
        except A2uiError as exc:
            raise SurfaceRenderError(str(exc)) from exc

        self._processor = MessageProcessor(
            catalogs=[self.catalog],
            action_handler=self._on_action,
            options=MessageProcessorOptions(
                validation_config=STRICT_VALIDATION,
                report_errors_only=True,
            ),
        )
        errors = self._processor.process_messages_with_errors(messages)
        if errors:
            raise SurfaceRenderError(
                "; ".join(surface_error_text(error) for error in errors)
            )
        surface = self._processor.model.get_surface(surface_id)
        if surface is None:
            raise SurfaceRenderError(f"surface {surface_id!r} was not created")
        self.surface = surface
        self.context = DataContext(surface=surface)
        self._action: dict[str, Any] | None = None
        self._subscriptions: list[Subscription] = []

    # --- the component tree --------------------------------------------------

    def component(self, component_id: str) -> Any:
        """One component's model, or None."""
        return self.surface.components_model.get(component_id)

    def children(self, component_id: str) -> list[str]:
        """The IDs this component references as children, in order."""
        return self.surface.components_model.get_child_ids(component_id)

    # --- data and bindings ---------------------------------------------------

    def resolve(self, value: Any) -> Any:
        """A component property, with its bindings/expressions resolved.

        A binding this build cannot evaluate renders as the empty value rather
        than failing the whole screen: the user can still see the rest and
        cancel.
        """
        try:
            return self.context.resolve_dynamic_value(value)
        except Exception:  # noqa: BLE001 - one bad binding is not the surface
            return None

    def bind(self, value: Any, apply) -> Any:
        """Apply a binding's current value and keep it updated; return the initial.

        Only a path binding subscribes.  A literal property is already applied
        by the caller, and a failed subscription is one widget's problem.
        """
        if not isinstance(value, dict) or "@path" not in value:
            return None
        try:
            subscription = self.context.subscribe_dynamic_value(value, apply)
        except Exception:  # noqa: BLE001 - the initial resolve already answered
            return None
        self._subscriptions.append(subscription)
        return subscription.value

    def write(self, value: Any, new_value: Any) -> None:
        """Write an input's new value to the path it is bound to.

        A literal input has no data-model home; it still renders, and its value
        reaches an action only if the action's context binds it.  The catalog's
        inputs are expected to bind; this is the no-op that keeps an unbound one
        from crashing a screen the model composed.
        """
        if not isinstance(value, dict):
            return
        path = value.get("@path")
        if not isinstance(path, str) or not path:
            return
        try:
            self.context.set(path, new_value)
        except Exception:  # noqa: BLE001 - a bad path is the model's, not a crash
            return

    # --- actions -------------------------------------------------------------

    def _on_action(self, action: dict[str, Any]) -> None:
        self._action = action

    def dispatch(self, component_id: str) -> dict[str, Any] | None:
        """Resolve and dispatch one button's action; return the outbound payload."""
        component = self.component(component_id)
        if component is None:
            return None
        action = component.properties.get("action")
        if not isinstance(action, dict):
            return None
        try:
            resolved = self.context.resolve_action(action, is_user_activated=True)
        except Exception:  # noqa: BLE001 - a bad action is not a crash
            return None
        self._action = None
        self.surface.dispatch_action(resolved, component_id)
        return self._action

    def dispose(self) -> None:
        """Drop every subscription and the surface's state."""
        for subscription in self._subscriptions:
            try:
                subscription.unsubscribe()
            except Exception:  # noqa: BLE001 - disposal is best-effort
                pass
        self._subscriptions.clear()
        try:
            self.surface.dispose()
        except Exception:  # noqa: BLE001 - disposal is best-effort
            pass
