/* JoyCaption's modes (docs/joycaption.md): the mode is the wording of the prompt. These are the prompts the model was trained on
   (fpgaminer/joycaption's README, "How to prompt JoyCaption"), with its three forms of each: no limit, "within N words", and a
   named length. The dashboard's picker writes one into the message box; nothing else about the request changes. */

import type { ModelInfo } from "./api"

export const CAPTION_MODES = ["formal", "casual", "straightforward", "stableDiffusion", "midjourney", "danbooru"] as const
export type CaptionMode = (typeof CAPTION_MODES)[number]

/* "words" asks for a count; the others are the named lengths the model knows. */
export const CAPTION_LENGTHS = ["any", "very short", "short", "medium-length", "long", "very long", "words"] as const
export type CaptionLength = (typeof CAPTION_LENGTHS)[number]

export const MIN_WORDS = 5
export const MAX_WORDS = 500
export const DEFAULT_WORDS = 60

const STRAIGHTFORWARD_BODY =
  "Begin with the main subject and medium. Mention pivotal elements—people, objects, scenery—using confident, definite language. " +
  "Focus on concrete details like color, shape, texture, and spatial relationships. Show how elements interact. " +
  "Omit mood and speculative wording. If text is present, quote it exactly. Note any watermarks, signatures, or compression artifacts. " +
  "Never mention what's absent, resolution, or unobservable details. Vary your sentence structure and keep the description concise, " +
  "without starting with “This image is…” or similar phrasing."

const DANBOORU_BASE =
  "Generate only comma-separated Danbooru tags (lowercase_underscores). Strict order: `artist:`, `copyright:`, `character:`, `meta:`, " +
  "then general tags. Include counts (1girl), appearance, clothing, accessories, pose, expression, actions, background. " +
  "Use precise Danbooru syntax. No extra text."

/* A model the picker is for: JoyCaption itself, or a preset of it (docs/presets.md). */
export function isCaptionModel(id: string, info?: Pick<ModelInfo, "preset">): boolean {
  const named = (value: string | undefined) => !!value && value.toLowerCase().includes("joycaption")
  return named(id) || named(info?.preset?.of)
}

/* The word count a person typed, kept in range; NaN and empty fall back to the default. */
export function clampWords(value: number | string): number {
  const n = typeof value === "number" ? value : parseInt(value, 10)
  if (!Number.isFinite(n)) return DEFAULT_WORDS
  return Math.min(MAX_WORDS, Math.max(MIN_WORDS, Math.round(n)))
}

/* JSON mode (docs/json-mode.md, docs/joycaption.md "Several pictures, and JSON mode"): the shape that was tried on the real model
   with a picture, a `caption`, a `mood` and `tags`. Every property is required (the engine's schema subset takes no optional ones). */
export const CAPTION_JSON_FORMAT = {
  type: "json_schema",
  json_schema: {
    name: "caption",
    schema: {
      type: "object",
      properties: { caption: { type: "string" }, mood: { type: "string" }, tags: { type: "array", items: { type: "string" } } },
      required: ["caption", "mood", "tags"],
    },
  },
} as const

/* The grammar decides what is allowed, the prompt what the model means to say: this is the prompt's half. */
export const CAPTION_JSON_PROMPT =
  "Answer as JSON with the keys caption (the description, as asked above), mood (one or two words) and tags (an array of short strings)."

/* The prompt for a mode and a length (`words` only matters for the length "words"); `json` adds the sentence that names the JSON keys. */
export function captionPrompt(mode: CaptionMode, length: CaptionLength = "any", words: number = DEFAULT_WORDS, json = false): string {
  const text = captionText(mode, length, words)
  return json ? `${text} ${CAPTION_JSON_PROMPT}` : text
}

function captionText(mode: CaptionMode, length: CaptionLength, words: number): string {
  const count = clampWords(words)
  const named = length !== "any" && length !== "words" ? length : ""
  const counted = length === "words"
  switch (mode) {
    case "formal":
    case "casual": {
      const tone = mode === "formal" ? "formal" : "casual"
      if (counted) return `Write a descriptive caption for this image in a ${tone} tone within ${count} words.`
      return `Write a ${named ? named + " " : ""}descriptive caption for this image in a ${tone} tone.`
    }
    case "straightforward":
      if (counted) return `Write a straightforward caption for this image within ${count} words. ${STRAIGHTFORWARD_BODY}`
      return `Write a ${named ? named + " " : ""}straightforward caption for this image. ${STRAIGHTFORWARD_BODY}`
    case "stableDiffusion": {
      const tail = "stable diffusion prompt that is indistinguishable from a real stable diffusion prompt."
      if (counted) return `Output a ${tail} ${count} words or less.`
      return `Output a ${named ? named + " " : ""}${tail}`
    }
    case "midjourney":
      if (counted) return `Write a MidJourney prompt for this image within ${count} words.`
      return `Write a ${named ? named + " " : ""}MidJourney prompt for this image.`
    case "danbooru":
      if (counted) return `${DANBOORU_BASE} ${count} words or less.`
      return named ? `${DANBOORU_BASE} ${named} length.` : DANBOORU_BASE
  }
}
