import crypto from "node:crypto";
import fs from "node:fs/promises";
import path from "node:path";

import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const DEFAULT_THRESHOLD = 0.05;

function parseArgs(argv) {
  const values = {};
  for (let index = 0; index < argv.length; index += 1) {
    const token = argv[index];
    if (!token.startsWith("--")) {
      throw new Error(`Unexpected argument: ${token}`);
    }
    const key = token.slice(2);
    const value = argv[index + 1];
    if (!value || value.startsWith("--")) {
      throw new Error(`Missing value for --${key}`);
    }
    values[key] = value;
    index += 1;
  }
  if (!values.snapshot || !values.output) {
    throw new Error("Usage: --snapshot <prediction_snapshot.json> --output <workbook.xlsx> [--results-dir <directory>] [--threshold <0..1>]");
  }
  return values;
}

function columnName(index) {
  let value = index + 1;
  let name = "";
  while (value > 0) {
    const remainder = (value - 1) % 26;
    name = String.fromCharCode(65 + remainder) + name;
    value = Math.floor((value - 1) / 26);
  }
  return name;
}

function scoreSortKey(score) {
  const [home, away] = String(score).split("-").map(Number);
  return [Number.isFinite(home) ? home : 999, Number.isFinite(away) ? away : 999];
}

function compareScores(left, right) {
  if (right.probability !== left.probability) {
    return right.probability - left.probability;
  }
  const [leftHome, leftAway] = scoreSortKey(left.score);
  const [rightHome, rightAway] = scoreSortKey(right.score);
  return leftHome - rightHome || leftAway - rightAway;
}

function displayScorelines(prediction, threshold) {
  const fullDistribution = Object.entries(prediction.ft90_score_probs ?? {})
    .map(([score, probability]) => ({ score, probability: Number(probability) }))
    .filter((item) => Number.isFinite(item.probability) && item.probability >= threshold)
    .sort(compareScores);
  if (fullDistribution.length > 0) {
    return fullDistribution;
  }
  return (prediction.scorelines_at_or_above_threshold ?? [])
    .map((item) => ({ score: String(item.score), probability: Number(item.probability) }))
    .filter((item) => Number.isFinite(item.probability) && item.probability >= threshold)
    .sort(compareScores);
}

function predictedResult(resultProbabilities) {
  const options = [
    ["主胜", Number(resultProbabilities.team_a_win)],
    ["平", Number(resultProbabilities.draw)],
    ["客胜", Number(resultProbabilities.team_b_win)],
  ];
  return options.sort((left, right) => right[1] - left[1])[0][0];
}

async function resultRecords(resultsDir, snapshotId, snapshotHash) {
  try {
    const files = await fs.readdir(resultsDir, { withFileTypes: true });
    const records = await Promise.all(
      files
        .filter((file) => file.isFile() && file.name.endsWith(".json"))
        .map(async (file) => JSON.parse(await fs.readFile(path.join(resultsDir, file.name), "utf8"))),
    );
    return new Map(
      records
        .filter(
          (record) =>
            record.record_type === "ft90_result_archive" &&
            record.snapshot_id === snapshotId &&
            record.snapshot_sha256 === snapshotHash,
        )
        .map((record) => [record.fixture_key, record.result]),
    );
  } catch (error) {
    if (error.code === "ENOENT") {
      return new Map();
    }
    throw error;
  }
}

function tableRange(lastColumn, lastRow) {
  return `A6:${columnName(lastColumn)}${lastRow}`;
}

function formatSheet(sheet, lastColumn, lastRow, candidateStart, candidateCount, columns) {
  const lastColumnName = columnName(lastColumn);
  sheet.showGridLines = false;
  sheet.mergeCells(`A1:${lastColumnName}1`);
  sheet.getRange("A1").values = [["90 分钟比分预测工作表"]];
  sheet.getRange("A1").format = {
    fill: "#17365D",
    font: { bold: true, color: "#FFFFFF", size: 16 },
    horizontalAlignment: "left",
    verticalAlignment: "center",
  };
  sheet.getRange("A1").format.rowHeight = 28;

  sheet.getRange(`A6:${lastColumnName}6`).format = {
    fill: "#1F4E78",
    font: { bold: true, color: "#FFFFFF" },
    horizontalAlignment: "center",
    verticalAlignment: "center",
    wrapText: true,
    borders: { preset: "outside", style: "thin", color: "#B4C7E7" },
  };
  sheet.getRange(`A7:${lastColumnName}${lastRow}`).format.borders = {
    insideHorizontal: { style: "thin", color: "#D9E2F3" },
    bottom: { style: "thin", color: "#D9E2F3" },
  };
  sheet.getRange(`A7:${lastColumnName}${lastRow}`).format.verticalAlignment = "center";
  sheet.getRange(`F7:J${lastRow}`).format.numberFormat = "0.0%";
  sheet.getRange(`F7:G${lastRow}`).format.numberFormat = "0.00";
  sheet.getRange(`C7:C${lastRow}`).format.numberFormat = "yyyy-mm-dd hh:mm";

  if (candidateCount > 0) {
    for (let index = 0; index < candidateCount; index += 1) {
      const probabilityColumn = columnName(candidateStart + index * 2 + 1);
      sheet.getRange(`${probabilityColumn}7:${probabilityColumn}${lastRow}`).format.numberFormat = "0.0%";
    }
  }

  sheet.getRange(`A6:${lastColumnName}${lastRow}`).format.autofitColumns();
  sheet.getRange(`D7:E${lastRow}`).format.columnWidth = 18;
  sheet.getRange(`K7:K${lastRow}`).format.columnWidth = 2;
  sheet.getRange(`A6:${lastColumnName}${lastRow}`).format.autofitRows();
  sheet.getRange(`A6:${lastColumnName}6`).format.rowHeight = 34;
  sheet.freezePanes.freezeRows(6);
  sheet.freezePanes.freezeColumns(5);

  sheet.tables.add(
    tableRange(lastColumn, lastRow),
    true,
    "PredictionRegister",
  );
  sheet.getRange(`${columnName(columns.actualHome)}7:${columnName(columns.actualAway)}${lastRow}`).format = {
    fill: "#FFF2CC",
  };
  sheet.dataValidations.add({
    range: `${columnName(columns.actualHome)}7:${columnName(columns.actualAway)}${lastRow}`,
    rule: { type: "whole", operator: "between", formula1: 0, formula2: 20 },
  });
  sheet.getRange(`${columnName(columns.candidateHit)}7:${columnName(columns.resultHit)}${lastRow}`).conditionalFormats.add(
    "containsText",
    { text: "是", format: { fill: "#E2F0D9", font: { color: "#375623", bold: true } } },
  );
  sheet.getRange(`${columnName(columns.candidateHit)}7:${columnName(columns.resultHit)}${lastRow}`).conditionalFormats.add(
    "containsText",
    { text: "否", format: { fill: "#FCE4D6", font: { color: "#9C0006" } } },
  );
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const snapshotPath = path.resolve(args.snapshot);
  const outputPath = path.resolve(args.output);
  const rawSnapshot = await fs.readFile(snapshotPath);
  const snapshot = JSON.parse(rawSnapshot.toString("utf8"));
  if (snapshot.record_type !== "prediction_snapshot" || !Array.isArray(snapshot.predictions)) {
    throw new Error("--snapshot must be a prediction_snapshot archive.");
  }
  const threshold = args.threshold === undefined ? DEFAULT_THRESHOLD : Number(args.threshold);
  if (!Number.isFinite(threshold) || threshold <= 0 || threshold >= 1) {
    throw new Error("--threshold must be greater than 0 and less than 1.");
  }
  try {
    await fs.access(outputPath);
    throw new Error(`Refusing to overwrite existing workbook: ${outputPath}`);
  } catch (error) {
    if (error.code !== "ENOENT") {
      throw error;
    }
  }

  const snapshotHash = crypto.createHash("sha256").update(rawSnapshot).digest("hex");
  const resultsDir = path.resolve(args["results-dir"] ?? path.join(path.dirname(snapshotPath), "results"));
  const actualResults = await resultRecords(resultsDir, snapshot.snapshot_id, snapshotHash);
  const fixtures = snapshot.predictions.map((item) => ({
    item,
    candidates: displayScorelines(item.prediction, threshold),
  }));
  const candidateCount = Math.max(1, ...fixtures.map((fixture) => fixture.candidates.length));

  const fixedHeaders = [
    "比赛键", "比赛日期", "开赛 UTC", "主队", "客队", "主队预期进球", "客队预期进球",
    "主胜概率", "平局概率", "客胜概率", "候选比分索引", "最高概率比分",
  ];
  const candidateHeaders = Array.from({ length: candidateCount }, (_, index) => [
    `候选 ${index + 1} 比分`, `候选 ${index + 1} 概率`,
  ]).flat();
  const outcomeHeaders = [
    "实际主队进球", "实际客队进球", "实际比分", "候选比分命中", "最高概率比分命中",
    "预测胜平负", "实际胜平负", "胜平负命中",
  ];
  const headers = [...fixedHeaders, ...candidateHeaders, ...outcomeHeaders];
  const candidateStart = fixedHeaders.length;
  const columns = {
    actualHome: candidateStart + candidateHeaders.length,
    actualAway: candidateStart + candidateHeaders.length + 1,
    actualScore: candidateStart + candidateHeaders.length + 2,
    candidateHit: candidateStart + candidateHeaders.length + 3,
    mapHit: candidateStart + candidateHeaders.length + 4,
    predictedResult: candidateStart + candidateHeaders.length + 5,
    actualResult: candidateStart + candidateHeaders.length + 6,
    resultHit: candidateStart + candidateHeaders.length + 7,
  };
  const rows = fixtures.map(({ item, candidates }, index) => {
    const fixture = item.fixture;
    const prediction = item.prediction;
    const result = actualResults.get(item.fixture_key);
    const excelRow = index + 7;
    const actualHomeColumn = columnName(columns.actualHome);
    const actualAwayColumn = columnName(columns.actualAway);
    const actualScoreColumn = columnName(columns.actualScore);
    const candidateHitColumn = columnName(columns.candidateHit);
    const mapHitColumn = columnName(columns.mapHit);
    const actualResultColumn = columnName(columns.actualResult);
    const firstCandidate = candidates[0]?.score ?? "";
    const candidateIndex = `|${candidates.map((candidate) => candidate.score).join("|")}|`;
    const candidateCells = Array.from({ length: candidateCount }, (_, candidateIndex) => {
      const candidate = candidates[candidateIndex];
      return candidate ? [candidate.score, candidate.probability] : [null, null];
    }).flat();
    return [
      item.fixture_key,
      fixture.date,
      fixture.kickoff_utc,
      fixture.team_a,
      fixture.team_b,
      prediction.expected_goals.team_a_ft90,
      prediction.expected_goals.team_b_ft90,
      prediction.ft90_result_probs.team_a_win,
      prediction.ft90_result_probs.draw,
      prediction.ft90_result_probs.team_b_win,
      candidateIndex,
      firstCandidate,
      ...candidateCells,
      result?.ft_a ?? null,
      result?.ft_b ?? null,
      `=IF(OR(${actualHomeColumn}${excelRow}="",${actualAwayColumn}${excelRow}=""),"",${actualHomeColumn}${excelRow}&"-"&${actualAwayColumn}${excelRow})`,
      `=IF(${actualScoreColumn}${excelRow}="","",IF(ISNUMBER(SEARCH("|"&${actualScoreColumn}${excelRow}&"|",${columnName(10)}${excelRow})),"是","否"))`,
      `=IF(${actualScoreColumn}${excelRow}="","",IF(${columnName(11)}${excelRow}=${actualScoreColumn}${excelRow},"是","否"))`,
      predictedResult(prediction.ft90_result_probs),
      `=IF(OR(${actualHomeColumn}${excelRow}="",${actualAwayColumn}${excelRow}=""),"",IF(${actualHomeColumn}${excelRow}>${actualAwayColumn}${excelRow},"主胜",IF(${actualHomeColumn}${excelRow}=${actualAwayColumn}${excelRow},"平","客胜")))`,
      `=IF(${actualResultColumn}${excelRow}="","",IF(${columnName(columns.predictedResult)}${excelRow}=${actualResultColumn}${excelRow},"是","否"))`,
    ];
  });

  const workbook = Workbook.create();
  const sheet = workbook.worksheets.add("预测记录");
  const sourceSheet = workbook.worksheets.add("档案来源");
  const lastRow = 6 + rows.length;
  const lastColumn = headers.length - 1;
  sheet.getRange("A2:B2").values = [["比分展示阈值", threshold]];
  sheet.getRange("D2:E2").values = [["比赛总数", null]];
  sheet.getRange("D3:E3").values = [["已录入赛果", null]];
  sheet.getRange("D4:G4").values = [["候选比分命中", null, "候选比分命中率", null]];
  sheet.getRange("D5:G5").values = [["最高概率比分命中", null, "最高概率比分命中率", null]];
  sheet.getRange("D6:G6").values = [["胜平负命中", null, "胜平负命中率", null]];
  sheet.getRange("E2").formulas = [[`=COUNTA(A7:A${lastRow})`]];
  sheet.getRange("E3").formulas = [[`=COUNT(${columnName(columns.actualHome)}7:${columnName(columns.actualHome)}${lastRow})`]];
  sheet.getRange("E4").formulas = [[`=COUNTIF(${columnName(columns.candidateHit)}7:${columnName(columns.candidateHit)}${lastRow},"是")`]];
  sheet.getRange("G4").formulas = [["=IF(E3=0,\"\",E4/E3)"]];
  sheet.getRange("E5").formulas = [[`=COUNTIF(${columnName(columns.mapHit)}7:${columnName(columns.mapHit)}${lastRow},"是")`]];
  sheet.getRange("G5").formulas = [["=IF(E3=0,\"\",E5/E3)"]];
  sheet.getRange("E6").formulas = [[`=COUNTIF(${columnName(columns.resultHit)}7:${columnName(columns.resultHit)}${lastRow},"是")`]];
  sheet.getRange("G6").formulas = [["=IF(E3=0,\"\",E6/E3)"]];
  sheet.getRange("B2").format.numberFormat = "0.0%";
  sheet.getRange("G4:G6").format.numberFormat = "0.0%";
  sheet.getRange("A2:G6").format = {
    fill: "#D9EAF7",
    borders: { preset: "outside", style: "thin", color: "#9EADBA" },
  };
  sheet.getRange("A2:A2").format.font = { bold: true };
  sheet.getRange("D2:D6").format.font = { bold: true };
  sheet.getRange("F4:F6").format.font = { bold: true };
  const formulaColumns = new Set([
    columns.actualScore,
    columns.candidateHit,
    columns.mapHit,
    columns.actualResult,
    columns.resultHit,
  ]);
  const valueRows = rows.map((row) => row.map((value, index) => (formulaColumns.has(index) ? null : value)));
  sheet.getRange(`A6:${columnName(lastColumn)}${lastRow}`).values = [headers, ...valueRows];
  for (const columnIndex of formulaColumns) {
    const column = columnName(columnIndex);
    sheet.getRange(`${column}7:${column}${lastRow}`).formulas = rows.map((row) => [row[columnIndex]]);
  }
  formatSheet(sheet, lastColumn, lastRow, candidateStart, candidateCount, columns);

  sourceSheet.showGridLines = false;
  sourceSheet.getRange("A1:B1").values = [["档案来源", "值"]];
  sourceSheet.getRange("A2:B10").values = [
    ["预测档案路径", snapshotPath],
    ["预测档案 SHA-256", snapshotHash],
    ["赛事 profile", snapshot.competition_id],
    ["预测档案 ID", snapshot.snapshot_id],
    ["预测截点 UTC", snapshot.as_of_utc],
    ["创建时间 UTC", snapshot.created_at_utc],
    ["模型类型", snapshot.model_strategy?.model_type ?? ""],
    ["赛果目录", resultsDir],
    ["已匹配赛果档案数", actualResults.size],
  ];
  sourceSheet.getRange("A1:B1").format = {
    fill: "#1F4E78",
    font: { bold: true, color: "#FFFFFF" },
  };
  sourceSheet.getRange("A2:A10").format.font = { bold: true };
  sourceSheet.getRange("A1:B10").format.borders = { preset: "outside", style: "thin", color: "#B4C7E7" };
  sourceSheet.getRange("A1:B10").format.autofitColumns();
  sourceSheet.getRange("B2:B10").format.columnWidth = 48;
  sourceSheet.getRange("B6:B7").format.numberFormat = "yyyy-mm-dd hh:mm:ss";

  await fs.mkdir(path.dirname(outputPath), { recursive: true });
  const output = await SpreadsheetFile.exportXlsx(workbook);
  await output.save(outputPath);
  console.log(outputPath);
}

main().catch((error) => {
  console.error(error.stack || error.message);
  process.exitCode = 1;
});
