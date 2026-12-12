//! Checks and costs of plans, and the Moving AI file formats.

use mapf_search::Conflict;
use serde_json::Value;
use wasm_bindgen::prelude::*;

use crate::bridge::{error, read, write};
use crate::graph::{AnyGraph, GraphInput, grid_output};
use crate::input::{check_paths, instance_output};
use crate::output::{self, ScenarioEntryJson};

/// Reads paths that all have a position.
fn read_paths(paths: &JsValue) -> Result<Vec<Vec<usize>>, JsValue> {
    let paths: Vec<Vec<usize>> = read("paths", paths)?;
    check_paths(&paths).map_err(|message| error(&message))?;

    Ok(paths)
}

/// See [`mapf_search::conflicts`].
///
/// # Errors
///
/// Throws if `paths` is invalid.
#[wasm_bindgen(skip_typescript)]
pub fn conflicts(paths: &JsValue) -> Result<JsValue, JsValue> {
    let found: Vec<Value> = mapf_search::conflicts(&read_paths(paths)?)
        .iter()
        .map(output::conflict)
        .collect();

    write(&found)
}

/// See [`mapf_search::first_conflict`].
///
/// # Errors
///
/// Throws if `paths` is invalid.
#[wasm_bindgen(js_name = firstConflict, skip_typescript)]
pub fn first_conflict(paths: &JsValue) -> Result<JsValue, JsValue> {
    let found: Option<Conflict> = mapf_search::first_conflict(&read_paths(paths)?);

    found.map_or(Ok(JsValue::UNDEFINED), |conflict| {
        write(&output::conflict(&conflict))
    })
}

/// See [`mapf_search::path_cost`].
///
/// # Errors
///
/// Throws if `path` is invalid.
#[wasm_bindgen(js_name = pathCost, skip_typescript)]
pub fn path_cost(path: &JsValue) -> Result<u32, JsValue> {
    Ok(mapf_search::path_cost(&read::<Vec<usize>>("path", path)?))
}

/// See [`mapf_search::sum_of_costs`].
///
/// # Errors
///
/// Throws if `paths` is invalid.
#[wasm_bindgen(js_name = sumOfCosts, skip_typescript)]
pub fn sum_of_costs(paths: &JsValue) -> Result<u32, JsValue> {
    Ok(mapf_search::sum_of_costs(&read::<Vec<Vec<usize>>>(
        "paths", paths,
    )?))
}

/// See [`mapf_search::makespan`].
///
/// # Errors
///
/// Throws if `paths` is invalid.
#[wasm_bindgen(skip_typescript)]
pub fn makespan(paths: &JsValue) -> Result<u32, JsValue> {
    Ok(mapf_search::makespan(&read::<Vec<Vec<usize>>>(
        "paths", paths,
    )?))
}

/// See [`mapf_search::position_at`].
///
/// # Errors
///
/// Throws if an argument is invalid.
#[wasm_bindgen(js_name = positionAt, skip_typescript)]
pub fn position_at(path: &JsValue, time: &JsValue) -> Result<JsValue, JsValue> {
    let path = [read::<Vec<usize>>("path", path)?];
    check_paths(&path).map_err(|message| error(&message))?;

    write(&mapf_search::position_at(&path[0], read("time", time)?))
}

/// See [`mapf_search::parse_map`].
///
/// # Errors
///
/// Throws if `text` is not a map.
#[wasm_bindgen(js_name = parseMap, skip_typescript)]
pub fn parse_map(text: &str) -> Result<JsValue, JsValue> {
    let grid = mapf_search::parse_map(text).map_err(|e| error(&e.to_string()))?;

    write(&grid_output(&grid))
}

/// See [`mapf_search::parse_scenario`].
///
/// # Errors
///
/// Throws if `text` is not a scenario.
#[wasm_bindgen(js_name = parseScenario, skip_typescript)]
pub fn parse_scenario(text: &str) -> Result<JsValue, JsValue> {
    let entries: Vec<ScenarioEntryJson> = mapf_search::parse_scenario(text)
        .map_err(|e| error(&e.to_string()))?
        .into_iter()
        .map(ScenarioEntryJson)
        .collect();

    write(&entries)
}

/// See [`mapf_search::scenario_instance`].
///
/// # Errors
///
/// Throws if an argument is invalid or the entries do not fit the grid.
#[wasm_bindgen(js_name = scenarioInstance, skip_typescript)]
pub fn scenario_instance(
    grid: &JsValue,
    entries: &JsValue,
    agents: &JsValue,
) -> Result<JsValue, JsValue> {
    let grid = AnyGraph::try_from(read::<GraphInput>("grid", grid)?)
        .map_err(|message| error(&format!("invalid grid: {message}")))?;
    let AnyGraph::Grid(grid) = grid else {
        return Err(error("invalid grid: expected a graph of type grid"));
    };
    let entries: Vec<_> = read::<Vec<ScenarioEntryJson>>("entries", entries)?
        .into_iter()
        .map(|ScenarioEntryJson(entry)| entry)
        .collect();
    let instance = mapf_search::scenario_instance(grid, &entries, read("agents", agents)?)
        .map_err(|e| error(&e.to_string()))?;

    write(&instance_output(&instance))
}
