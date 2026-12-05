import { Braces, ChevronDown, ScanText } from "lucide-react"

import { useLocale } from "@/i18n"
import { CAPTION_LENGTHS, CAPTION_MODES, MAX_WORDS, MIN_WORDS, type CaptionLength, type CaptionMode } from "@/lib/caption"

interface CaptionModesProps {
  /* null until a mode is picked: the picker writes into the message box, it never decides anything on its own. */
  mode: CaptionMode | null
  length: CaptionLength
  words: number
  /* JSON mode: the answer is an object of caption, mood and tags (the request carries the schema). */
  json: boolean
  onJson: (json: boolean) => void
  onMode: (mode: CaptionMode) => void
  onLength: (length: CaptionLength) => void
  onWords: (words: number) => void
}

/* What JoyCaption does with a picture is chosen by the wording of the prompt (docs/joycaption.md). This row, above the
   message box of a JoyCaption chat, writes the wording the model was trained on: a mode, how long, optionally a word count. */
export default function CaptionModes({ mode, length, words, json, onJson, onMode, onLength, onWords }: CaptionModesProps) {
  const { t } = useLocale()
  return <div className="caption-modes" role="group" aria-label={t("caption.label")}>
    <label className="image-chip" title={t("caption.modeHelp")}>
      <ScanText />
      <select aria-label={t("caption.mode")} value={mode ?? ""} onChange={event => { if (event.target.value) onMode(event.target.value as CaptionMode) }}>
        <option value="" disabled>{t("caption.pick")}</option>
        {CAPTION_MODES.map(key => <option key={key} value={key}>{t(`caption.mode.${key}`)}</option>)}
      </select>
      <ChevronDown className="image-caret" />
    </label>
    <label className="image-chip" title={t("caption.lengthHelp")}>
      <select aria-label={t("caption.length")} value={length} onChange={event => onLength(event.target.value as CaptionLength)}>
        {CAPTION_LENGTHS.map(key => <option key={key} value={key}>{t(`caption.length.${key}`)}</option>)}
      </select>
      <ChevronDown className="image-caret" />
    </label>
    {length === "words" && <label className="image-chip">
      <input className="caption-words" type="number" inputMode="numeric" min={MIN_WORDS} max={MAX_WORDS} value={words}
        aria-label={t("caption.words")} onChange={event => onWords(Number(event.target.value))} />
      <span>{t("caption.wordsUnit")}</span>
    </label>}
    <button type="button" className="reasoning-chip" aria-pressed={json} title={t("caption.jsonHelp")} onClick={() => onJson(!json)}>
      <Braces />{t("caption.json")}
    </button>
  </div>
}
