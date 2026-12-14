import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {runInNewContext} from "node:vm";

const code = readFileSync(new URL("../web_twitch/workspace.js", import.meta.url), "utf8");
const {studioBatchSummary, studioBatchNote} = runInNewContext(
  code.slice(0, code.indexOf("function studioThumb")) + "\n({studioBatchSummary,studioBatchNote})");
const saved = studioBatchSummary(0, 7, 9);
assert.equal(saved, "Сохранено 7 из 9 · С текущим оформлением 0 из 9");
assert.equal(studioBatchNote("Готово 7 из 9. Требуют исправления: 2"), "Требуют исправления: 2");
assert.equal(studioBatchNote("Ошибка Fish"), "Ошибка Fish");
assert.equal(studioBatchSummary(7, 7, 9), "Готово 7 из 9");
assert.equal(studioBatchSummary(0, 0, 0), "Подборка пуста");
assert.equal(studioBatchNote("Готово 0 из 9. Требуют исправления: 9", 2), "Замечания к клипам: 2");
