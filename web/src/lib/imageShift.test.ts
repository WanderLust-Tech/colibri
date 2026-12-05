import { afterEach, describe, expect, it, vi } from "vitest"

import { generateImage, listModelInfo, shiftLimits, type GenerateImageOptions, type ShiftLimits } from "./api"
import { clampShift, shiftToSend } from "./images"
import { parseRecord, refillFrom } from "./mediaMeta"

const OWN: ShiftLimits = { default: 3, min: 1, max: 10 }

afterEach(() => { vi.unstubAllGlobals() })

describe("the time shift the controls hold", () => {
  it("is rounded to a tenth and kept inside the model's range", () => {
    expect(clampShift(5, OWN)).toBe(5)
    expect(clampShift(2.54, OWN)).toBe(2.5)
    expect(clampShift(2.55, OWN)).toBe(2.6)
    expect(clampShift(0.2, OWN)).toBe(1)
    expect(clampShift(12, OWN)).toBe(10)
    expect(clampShift(Number.NaN, OWN)).toBe(3)
    expect(clampShift(Number.POSITIVE_INFINITY, OWN)).toBe(3)
    expect(clampShift(4, { default: 2, min: 1.5, max: 4 })).toBe(4)
    expect(clampShift(5, { default: 2, min: 1.5, max: 4 })).toBe(4)
  })

  it("is sent only when it is a value the person chose, not the model's own", () => {
    expect(shiftToSend(null, OWN)).toBeUndefined()
    expect(shiftToSend(3, OWN)).toBeUndefined()
    expect(shiftToSend(3.04, OWN)).toBeUndefined()          // a tenth rounds to the model's own
    expect(shiftToSend(5, OWN)).toBe(5)
    expect(shiftToSend(2.5, OWN)).toBe(2.5)
    expect(shiftToSend(12, OWN)).toBe(10)
    expect(shiftToSend(0.1, OWN)).toBe(1)
    expect(shiftToSend(5, undefined)).toBeUndefined()        // a model with no shift never gets one
  })
})

describe("the model listing", () => {
  const listing = (data: unknown[]) => vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(JSON.stringify({ data }), { headers: { "content-type": "application/json" } })))

  it("says which image model has a shift and its range", async () => {
    listing([
      { id: "z-image-turbo-colibri", capabilities: ["image_generation"], image: { default_width: 768, shift: { default: 3, min: 1, max: 10 } } },
      { id: "qwen-image-2.1-colibri", capabilities: ["image_generation", "image_edit"], image: { default_width: 768 } },
      { id: "gemma-4-colibri", capabilities: ["chat"] },
    ])
    const infos = await listModelInfo("http://localhost:8000/v1", "k")
    expect(infos.find((m) => m.id === "z-image-turbo-colibri")?.imageShift).toEqual(OWN)
    expect(infos.find((m) => m.id === "qwen-image-2.1-colibri")?.imageShift).toBeUndefined()
    expect(infos.find((m) => m.id === "gemma-4-colibri")?.imageShift).toBeUndefined()
  })

  it("ignores a shift block that makes no sense, and one on a model that is not an image model", async () => {
    for (const shift of [{ default: 3, min: 5, max: 4 }, { default: 0.5, min: 1, max: 10 }, { default: 11, min: 1, max: 10 },
      { default: "3", min: 1, max: 10 }, { default: 3, min: 1 }, { default: 3, min: 0, max: 10 }, [], 3, null, "x"]) {
      expect(shiftLimits({ shift }), JSON.stringify(shift)).toBeUndefined()
    }
    expect(shiftLimits(undefined)).toBeUndefined()
    expect(shiftLimits({})).toBeUndefined()
    listing([{ id: "other", capabilities: ["chat"], image: { shift: { default: 3, min: 1, max: 10 } } }])
    expect((await listModelInfo("http://localhost:8000/v1", "k"))[0].imageShift).toBeUndefined()
  })
})

describe("the request and the picture", () => {
  const sse = (event: string, data: unknown) => `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`
  const completed = (colibri: Record<string, unknown>) => new Response(
    sse("image_generation.completed", { created: 1, data: [{ b64_json: "iVBORw0KGgo=" }], colibri: { width: 512, height: 512, seed: 7, steps: 8, ...colibri } }) + "data: [DONE]\n\n",
    { headers: { "content-type": "text/event-stream" } })
  const options = (extra: Partial<GenerateImageOptions> = {}): GenerateImageOptions => ({
    baseUrl: "http://localhost:8000/v1", apiKey: "k", model: "z-image-turbo-colibri", prompt: "a fox", width: 512, height: 512, steps: 8, seed: 7,
    signal: new AbortController().signal, ...extra,
  })
  const body = (fetchMock: ReturnType<typeof vi.fn>) => JSON.parse(String((fetchMock.mock.calls[0][1] as RequestInit).body)) as Record<string, unknown>

  it("sends the shift when there is one and the picture remembers it", async () => {
    const fetchMock = vi.fn().mockResolvedValue(completed({ shift: 5 }))
    vi.stubGlobal("fetch", fetchMock)
    const image = await generateImage(options({ shift: 5 }))
    expect(body(fetchMock)).toMatchObject({ shift: 5, steps: 8, seed: 7 })
    expect(image.shift).toBe(5)
  })

  it("sends nothing about it, and keeps nothing, when none was chosen", async () => {
    const fetchMock = vi.fn().mockResolvedValue(completed({ shift: 3 }))      // the engine says the model's own: not the person's choice
    vi.stubGlobal("fetch", fetchMock)
    const image = await generateImage(options())
    expect(body(fetchMock)).not.toHaveProperty("shift")
    expect(image).not.toHaveProperty("shift")
  })

  it("believes the server over its own request, and falls back to the request when the server says nothing", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(completed({ shift: 4.9 })))
    expect((await generateImage(options({ shift: 5 }))).shift).toBe(4.9)
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(completed({})))
    expect((await generateImage(options({ shift: 5 }))).shift).toBe(5)
  })
})

describe("a saved picture's settings", () => {
  const record = (extra: Record<string, unknown>) => JSON.stringify({ app: "colibri", version: 1, kind: "image", model: "z-image-turbo-colibri", prompt: "a fox", width: 512, height: 512, steps: 8, seed: 7, ...extra })

  it("carry the shift of a picture, and the page puts it back", () => {
    const settings = parseRecord(record({ shift: 6.5 }))!
    expect(settings.shift).toBe(6.5)
    const plan = refillFrom(settings, ["z-image-turbo-colibri"], {})
    expect(plan).toMatchObject({ model: "z-image-turbo-colibri", shift: 6.5, steps: 8, seed: "7" })
  })

  it("have none when the picture had none, or a value that is not a number", () => {
    expect(parseRecord(record({}))!.shift).toBeUndefined()
    expect(parseRecord(record({ shift: "6" }))!.shift).toBeUndefined()
    const plan = refillFrom(parseRecord(record({}))!, ["z-image-turbo-colibri"], {})
    expect("shift" in plan).toBe(false)
  })

  it("are not read from a song, whose shift is the sampler's", () => {
    const song = parseRecord(JSON.stringify({ app: "colibri", version: 1, kind: "music", prompt: "calm piano", shift: 3, steps: 8, seed: 1 }))!
    expect(song.shift).toBeUndefined()
  })
})
