import { describe, expect, it } from "vitest"

import { CAPTION_JSON_FORMAT, CAPTION_JSON_PROMPT, CAPTION_MODES, CAPTION_LENGTHS, DEFAULT_WORDS, MAX_WORDS, MIN_WORDS, captionPrompt, clampWords, isCaptionModel } from "./caption"

describe("which models get the picker", () => {
  it("is JoyCaption and the presets of it, whatever the case", () => {
    expect(isCaptionModel("joycaption-beta-one-colibri")).toBe(true)
    expect(isCaptionModel("JoyCaption-Beta-One")).toBe(true)
    expect(isCaptionModel("tags", { preset: { of: "joycaption-beta-one-colibri", defaults: {} } })).toBe(true)
    expect(isCaptionModel("gemma-4-e4b-colibri")).toBe(false)
    expect(isCaptionModel("terse", { preset: { of: "qwen3-coder-30b-a3b-colibri", defaults: {} } })).toBe(false)
  })
})

describe("the prompts are the ones the model was trained on", () => {
  it("writes each mode with no limit", () => {
    expect(captionPrompt("formal")).toBe("Write a descriptive caption for this image in a formal tone.")
    expect(captionPrompt("casual")).toBe("Write a descriptive caption for this image in a casual tone.")
    expect(captionPrompt("midjourney")).toBe("Write a MidJourney prompt for this image.")
    expect(captionPrompt("stableDiffusion")).toBe(
      "Output a stable diffusion prompt that is indistinguishable from a real stable diffusion prompt.")
    expect(captionPrompt("danbooru")).toMatch(/^Generate only comma-separated Danbooru tags \(lowercase_underscores\)\. Strict order: `artist:`.*No extra text\.$/)
    expect(captionPrompt("straightforward")).toMatch(/^Write a straightforward caption for this image\. Begin with the main subject and medium\./)
    expect(captionPrompt("straightforward")).toContain("“This image is…”")
  })

  it("names a length where the model's templates have {length}", () => {
    expect(captionPrompt("formal", "long")).toBe("Write a long descriptive caption for this image in a formal tone.")
    expect(captionPrompt("casual", "very short")).toBe("Write a very short descriptive caption for this image in a casual tone.")
    expect(captionPrompt("midjourney", "medium-length")).toBe("Write a medium-length MidJourney prompt for this image.")
    expect(captionPrompt("stableDiffusion", "short")).toBe(
      "Output a short stable diffusion prompt that is indistinguishable from a real stable diffusion prompt.")
    expect(captionPrompt("straightforward", "long")).toMatch(/^Write a long straightforward caption for this image\. Begin/)
    expect(captionPrompt("danbooru", "short")).toMatch(/No extra text\. short length\.$/)
  })

  it("counts words where the model's templates have {word_count}", () => {
    expect(captionPrompt("formal", "words", 80)).toBe("Write a descriptive caption for this image in a formal tone within 80 words.")
    expect(captionPrompt("midjourney", "words", 30)).toBe("Write a MidJourney prompt for this image within 30 words.")
    expect(captionPrompt("stableDiffusion", "words", 40)).toBe(
      "Output a stable diffusion prompt that is indistinguishable from a real stable diffusion prompt. 40 words or less.")
    expect(captionPrompt("straightforward", "words", 50)).toMatch(/^Write a straightforward caption for this image within 50 words\. Begin/)
    expect(captionPrompt("danbooru", "words", 25)).toMatch(/No extra text\. 25 words or less\.$/)
  })

  it("never leaves a placeholder in the text", () => {
    for (const mode of CAPTION_MODES) for (const length of CAPTION_LENGTHS) {
      const text = captionPrompt(mode, length, 70)
      expect(text).not.toMatch(/\{|\}|undefined|NaN/)
      expect(text.length).toBeGreaterThan(20)
    }
  })

  it("keeps the count in range and falls back when it is not a number", () => {
    expect(clampWords(1)).toBe(MIN_WORDS)
    expect(clampWords(100000)).toBe(MAX_WORDS)
    expect(clampWords(12.6)).toBe(13)
    expect(clampWords("")).toBe(DEFAULT_WORDS)
    expect(clampWords(NaN)).toBe(DEFAULT_WORDS)
    expect(captionPrompt("formal", "words", 9999)).toContain(`within ${MAX_WORDS} words`)
  })
})

describe("JSON mode", () => {
  it("adds the sentence that names the keys, and only when asked", () => {
    for (const mode of CAPTION_MODES) {
      expect(captionPrompt(mode, "long", 30, true)).toBe(`${captionPrompt(mode, "long", 30)} ${CAPTION_JSON_PROMPT}`)
      expect(captionPrompt(mode, "long", 30)).not.toContain("JSON")
    }
    expect(CAPTION_JSON_PROMPT).toMatch(/caption.*mood.*tags/)
  })

  it("is a schema in the engine's subset: every property required, strings and an array of strings", () => {
    const schema = CAPTION_JSON_FORMAT.json_schema.schema
    expect(CAPTION_JSON_FORMAT.type).toBe("json_schema")
    expect(Object.keys(schema.properties)).toEqual(["caption", "mood", "tags"])
    expect([...schema.required]).toEqual(Object.keys(schema.properties))
    expect(schema.properties.tags).toEqual({ type: "array", items: { type: "string" } })
  })
})
