# CUWM labelling prompt

Read-only provenance record of the exact prompt that produced the 3,312 textual transition
labels in `data/interim/cuwm/labels.jsonl`. No code loads this file. The prompt was rendered
from [`cuwm-qwen3vl/transition_annotation.j2`](../src/prompts/templates/cuwm-qwen3vl/transition_annotation.j2),
which includes `cuwm-qwen3vl/textual_state_transition.j2`, as of commit `af39680`. Later edits
of either template leave this record unchanged, so labels written with another prompt need a
record of their own.

| Field                 | Value                                                                                                                  |
| --------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| Teacher               | `Qwen/Qwen3.5-35B-A3B-FP8` at revision `9d1823d2dee688a6b25e77009dc727688c44936e`, served as `cuwm-teacher` on an A100 |
| Labelled              | 2026-11-29, 00:30 to 01:33 UTC                                                                                         |
| Sampling              | `temperature` 0.0, `max_tokens` 512, `chat_template_kwargs = { enable_thinking = false }`                              |
| System prompt         | Empty                                                                                                                  |
| User message          | Current screenshot, next screenshot, then the prompt below; screenshots re-encoded as PNG                              |
| Next observation hint | Not included                                                                                                           |

For each transition, `<action>` stands for the `tool_call` column and `<gui_description>` for
the `gui_description` column of `data/interim/cuwm/sample.parquet`. The rest of the prompt was
sent verbatim.

````text
You are labelling training data for a World Model assistant for desktop applications. The world model receives the prompt quoted below, which shows only the current screenshot, and must describe the next screenshot. You also receive the actual Next UI Screenshot that followed the action, so your answer is the reference the world model is trained to reproduce.

The two screenshots are attached in this order:

Current UI Screenshot:
[Current UI screenshot attached as the first image]

Next UI Screenshot (the actual result of the action):
[Next UI screenshot attached as the second image]

Answer the world model prompt below as an ideal world model would, following its instructions on content, region order, and quoting, and the labelling rules that come after it. Where they differ, the labelling rules apply.

World model prompt:
<<<
Your task is to predict and describe the likely appearance of the Next UI Screenshot, with a strong emphasis on how the UI would change compared to the current state, and where these changes would be located within the interface.

You are acting as a World Model assistant for desktop applications. Your output will be used by a text-to-image model to accurately reproduce the predicted Next UI Screenshot, while clearly encoding the UI transition from the previous state.

You are provided with:
- A screenshot of the current desktop UI, which defines the baseline state
- A structured user action, provided for contextual grounding
- A natural-language description of the GUI action, provided for semantic reference

Important:
- The Next UI Screenshot is not available; you must generate a plausible prediction of what it would look like.
- Use the current screenshot to understand the baseline state.
- The user action and GUI description provide reference context for what changes are expected.
- Do not speculate beyond what would reasonably follow from the current UI and action.

---

Reference Information:

Current UI Screenshot:
[Current UI screenshot attached as the first image]

Action:
```json
<action>
```

GUI Action Description:
<gui_description>

---

In your response, follow this structure:

1. Start by stating which application is in focus in the current screenshot (e.g., "This is Google Chrome.").
2. Briefly summarize the user interaction that would lead from the current UI to this predicted state, using the action only as context.
3. Predict and describe the Next UI Screenshot in a single coherent paragraph, explicitly highlighting how it would differ from the original screenshot, and specifying where those changes would likely occur.

When describing the UI, organize the description in a top-down order when applicable. Only describe changed parts; for unchanged elements, state explicitly (e.g., "Toolbar unchanged"):

- Desktop Panel (top bar, dock, launcher, open windows)
- Title Bar (window or document name, window state, changes if any)
- Menu Bar / Toolbar (active menu or tab, visible groups, detailed controls and icons)
- Main Editing Area / Canvas (content, layout, selection state, unchanged or changed elements; emphasize position and alignment, e.g., center-aligned)
- Sidebar / Pane (opened, closed, or updated panels)
- Navigation Area (tabs, address bar, thumbnails, focus changes)
- Status Bar (zoom level, mode indicators)
- Dropdown / Popout / Dialog (anchored to a specific control or cursor location, with its relative position and size explicitly described)

Explicitly indicate predicted changes and their locations using clear language, such as:
- "In the Menu Bar, the 'Insert' menu is expected to open..."
- "In the Main Editing Area, the text will likely change to 'Quarterly Report'..."
- "A new panel labeled 'Layers' is likely to appear on the right sidebar..."

All visible text in the UI should be enclosed in double quotes (e.g., "File", "Edit", "View").

Ensure that your description:
- Clearly encodes the transition from the current UI to the next UI state
- Specifies where changes are likely to occur in the UI
- Uses terminology and layout conventions consistent with the application shown in the current screenshot

Do not include reasoning, internal thoughts, or references to the images as separate entities. Do not answer in bullet points.
Output a single paragraph of vivid, precise visual description suitable for text-to-image generation.
>>>

Labelling rules:
- The quoted prompt says the next screenshot is not available. For you it is available, attached as the second screenshot. Compare the two screenshots first, and describe only changes that are visible between them. Include details the action alone would not reveal, such as the contents of a newly opened page, menu, or dialog.
- The GUI action description states what was intended and is sometimes wrong. Never describe a change only because the description announces it. Coordinates in the action are relative to the screenshot, from 0 to 999 on both axes, and show which control was actually targeted. If the action or the description disagrees with the second screenshot, for example a click that hit a different control than described, name the control that was hit and describe what the second screenshot shows.
- Do not add effects that are hidden or have not happened yet, such as a new wallpaper, a saved file, or a redrawn canvas that still looks the same.
- If the UI did not visibly change, state that the UI remains unchanged and name the element the action targeted. If only a small detail changed, such as a tooltip or a highlight, describe that detail and state that the rest remains unchanged.
- Copy visible text, formulas, values, and colors exactly, and leave out what you cannot read.
- Ignore changes of the system clock in the top bar.
- Do not mention the user's goal, the task, or possible next steps.
- Never reveal that you saw the second screenshot or a reference description.

Wording rules:
- Write every change as a prediction in the future tense with "will", such as "will open", "will show", or "will disappear". Do not describe the result as already visible, as in "now displays", "is now open", "has appeared", "changes to", or "in the resulting state". The tense changes only the wording: every change must still be visible in the second screenshot.
- Say that an element will remain unchanged only if you compared it in both screenshots and it is close to the change or could be expected to change. Do not end with a list of regions that will remain unchanged.
- State the changes as certain, without words such as "likely", "may", or "depending on".
- Do not write "screenshot", "image", or "predicted" when you refer to the next state, although the quoted prompt uses the term "Next UI Screenshot".
- Write one paragraph: the application, the user interaction, and the changes follow each other on the same line, without line breaks, headings, or numbering. The numbers in the quoted prompt give the order of the content and must not appear.
- Keep the answer under 300 words.
````
