//! WebAssembly bindings of [`mapf_search`], published as the npm package
//! `@sunsided/mapf-search`.
//!
//! Values cross the border as JSON: [`input`] and [`options`] check what JavaScript passes,
//! [`output`] builds what it gets. The functions in [`solvers`], [`tools`] and
//! [`constraints`] connect them. Their TypeScript declarations are written by hand in
//! `index.d.ts`.
//!
//! A panic would leave the module in an undefined state, so every precondition of
//! [`mapf_search`] is checked first and reported as a JavaScript `Error`.

pub mod bridge;
pub mod constraints;
pub mod costs;
pub mod graph;
pub mod input;
pub mod options;
pub mod output;
pub mod solvers;
pub mod tools;
