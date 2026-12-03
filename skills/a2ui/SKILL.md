---
name: a2ui
description: Show an interactive A2UI surface (a confirmation, a short form, or a choice) in the user's terminal. Use when a question needs more than yes/no or structured input, then act on the submitted action.
---

# A2UI surfaces

A2UI is a declarative UI: you send JSON describing components, the terminal
draws them with native widgets, and the user's submission comes back as the
tool result. Read `ui_catalog` first — it is the exact catalog this window
draws, and a component outside it is refused.

## The two tools

- `ui_catalog()` — the catalog ID, components, functions, and instructions.
- `ui_surface(messages, title="")` — show one surface and **wait**. The call
  returns the user's action, or the sentence `The user cancelled the surface.`
  Do not pass `_async`; a surface needs the window that called it.

A surface is one `createSurface` plus optional `updateComponents` /
`updateDataModel` in the same call. The `catalogId` must be the one
`ui_catalog` returned (the shipped terminal catalog is
`https://slife2.local/a2ui/terminal/catalog.json`).

## Components

`Text`, `Row`, `Column`, `Card`, `Divider`, `Button`, `TextField`, `CheckBox`,
`ChoicePicker`, `Slider`.

- Layout with `Row`/`Column`; `Card` groups one child (the terminal draws a
  left rule).
- Every `TextField` needs a `label`; inputs bind `value` to `{"@path": "/field"}`.
- A `Button` has `child` (a `Text` ID used as its label) and
  `action.event` — never `action.functionCall` in this build.
- **Every surface needs at least one Button** with an `action.event`: that is
  how the user submits. A surface without one is refused rather than drawn
  with no way out.
- `ChoicePicker` values are string lists (`variant` `mutuallyExclusive` or
  `multipleSelection`).
- A `Slider` takes plain-number `min` (default 0) and `max` (required), and a
  `value` bound to a number. `steps` is the number of divisions, not a step
  size: `{"min": 1, "max": 5, "steps": 4}` snaps to whole numbers; omit it for
  a continuous slider.
- No images, video, audio, or icons.

## Example: a confirmation

```json
[
  {
    "version": "1.0",
    "createSurface": {
      "surfaceId": "confirm",
      "catalogId": "https://slife2.local/a2ui/terminal/catalog.json",
      "dataModel": {},
      "components": [
        {"id": "root", "component": "Column", "children": ["message", "ok"]},
        {"id": "message", "component": "Text", "text": "Delete 3 files?"},
        {
          "id": "ok",
          "component": "Button",
          "child": "ok_label",
          "action": {"event": {"name": "confirm", "context": {"files": 3}}}
        },
        {"id": "ok_label", "component": "Text", "text": "Delete"}
      ]
    }
  }
]
```

The tool result is the renderer's action:

```json
{"action": {"name": "confirm", "surfaceId": "confirm", "sourceComponentId": "ok", "timestamp": "...", "context": {"files": 3}}}
```

## Example: a short form

```json
[
  {
    "version": "1.0",
    "createSurface": {
      "surfaceId": "profile",
      "catalogId": "https://slife2.local/a2ui/terminal/catalog.json",
      "dataModel": {"name": "Ada"},
      "components": [
        {"id": "root", "component": "Column", "children": ["title", "name", "save"]},
        {"id": "title", "component": "Text", "text": "Edit profile"},
        {"id": "name", "component": "TextField", "label": "Name", "value": {"@path": "/name"}},
        {
          "id": "save",
          "component": "Button",
          "child": "save_label",
          "action": {"event": {"name": "saveProfile", "context": {"name": {"@path": "/name"}}}}
        },
        {"id": "save_label", "component": "Text", "text": "Save"}
      ]
    }
  }
]
```

## After the answer

The action's `context` is what the user chose. Continue the turn with it — read
the value, call another tool, or reply. If the user cancelled, say so and ask
whether they want to try again; do not call the same surface unchanged.

Only a turn with a watched terminal window can answer one. A WeChat, peer,
scheduled, or subagent turn has nobody to draw it on; the call is refused, so
use plain text there.

## Recipes

**Model settings.** A surface is the natural form for the `model_*` tools:
`model_get` the entry, render a form prefilled from it (TextFields for
`temperature`, `max_tokens`, `context_window`, `top_p`; CheckBoxes for
`reasoning` and image input; optionally a ChoicePicker of `model_list` rows),
then merge the action into the entry and call `model_set`. Offer
`model_switch` if the user wants the conversation moved to it. The
conversions are the model's: a TextField's value is a **string even for
`variant: "number"`**, so cast `temperature`/`top_p` to float and
`max_tokens`/`context_window` to int; the image box becomes the `input` list
(`["text"]` plus `"image"` when ticked), and `provider`/`compat`/`model.model`
stay as `model_get` returned them. A new provider also needs `api` and
`base_url`, and its `api_key` is a `${VAR}` reference: **never collect the
secret itself** — the submission is kept as the tool result. The same shape
fits any tool with several arguments: read the tool's schema (or the current
resource), prefill what is known, and pass the action on to the tool.

**Confirmations with choices.** For a destructive or expensive call, a Button
per outcome (`primary` for the safe one) plus a CheckBox the user must tick is
clearer than a yes/no approval, and the action carries which choice was made.
