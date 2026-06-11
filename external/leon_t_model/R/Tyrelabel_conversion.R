
# library(readxl)

# Tyre_Label_table <- readxl::read_excel("data/Tyre_conversion.xlsx", sheet = "Label fuel efficiency class",skip=1)

lookup_RolCoef_Tlabel <- function(Label_fuelleff,
                            Vehicle_class,
                            Tyre_Label_table,
                            debug = TRUE) {
  
  if (debug) {
    cat("\n🔧 [fRolCoef_Tlabel] INPUTS\n")
    cat("  Label_fuelleff :", Label_fuelleff, "\n")
    cat("  Vehicle_class  :", Vehicle_class, "\n")
  }
  
  tbl <- Tyre_Label_table %>%
    mutate(
      Label_fuel_efficiency_class = trimws(as.character(Label_fuel_efficiency_class))
    )
  
  if (debug) {
    cat("\n🔧 [fRolCoef_Tlabel] AVAILABLE LABELS:\n")
    print(unique(tbl$Label_fuel_efficiency_class))
    cat("🔧 [fRolCoef_Tlabel] COLUMN NAMES:\n")
    print(names(tbl))
  }
  
  dataprep <- tbl %>%
    pivot_longer(
      cols = C1_min:C3_max,
      names_to = "trclass_min_max",
      values_to = "roll_coefficient"
    ) %>%
    separate(
      trclass_min_max,
      into = c("Vehicle_class_tbl", "Class_MinMax"),
      sep = "_"
    )
  
  if (debug) {
    cat("\n🔧 [fRolCoef_Tlabel] DATAPREP PREVIEW:\n")
    print(head(dataprep, 10))
  }
  
  min_val <- dataprep %>%
    filter(
      Vehicle_class_tbl == Vehicle_class,
      Class_MinMax == "min",
      Label_fuel_efficiency_class == Label_fuelleff
    ) %>%
    pull(roll_coefficient)
  
  max_val <- dataprep %>%
    filter(
      Vehicle_class_tbl == Vehicle_class,
      Class_MinMax == "max",
      Label_fuel_efficiency_class == Label_fuelleff
    ) %>%
    pull(roll_coefficient)
  
  if (debug) {
    cat("\n🔧 [fRolCoef_Tlabel] MATCH RESULT\n")
    cat("  min_val length:", length(min_val), " value:", min_val, "\n")
    cat("  max_val length:", length(max_val), " value:", max_val, "\n")
  }
  
  if (length(min_val) != 1 || length(max_val) != 1) {
    stop(
      "❌ Tyre label lookup failed\n",
      "  Label_fuelleff = ", Label_fuelleff, "\n",
      "  Vehicle_class  = ", Vehicle_class, "\n"
    )
  }
  
  list(
    min = as.numeric(min_val) / 1000,
    max = as.numeric(max_val) / 1000
  )
}

lookup_GripIndex_Tlabel <- function(Label_wetgrip, Vehicle_class, Tyre_Label_table) {
  
  cat("\n🔧 [GripIndex] INPUTS — Label:", Label_wetgrip, "| Class:", Vehicle_class, "\n")
  cat("🔧 [GripIndex] COLUMN NAMES:", paste(names(Tyre_Label_table), collapse=", "), "\n")
  
  # Normalise the label column name — adjust "Label_wet_grip_class" to whatever it actually is
  label_col <- names(Tyre_Label_table)[1]   # assume first col is the label
  
  dataprep <- Tyre_Label_table |>
    rename(Label_wet_grip_class = 1) |>      # standardise name regardless of what's in Excel
    mutate(Label_wet_grip_class = trimws(as.character(Label_wet_grip_class))) |>
    pivot_longer(cols = C1_min:C3_max, names_to = "trclass_min_max", values_to = "Grip_Index") |>
    separate(trclass_min_max, into = c("Vehicle_class_tbl", "Class_MinMax"), sep = "_")
  
  safe_label <- if (is.na(Label_wetgrip) || Label_wetgrip == "NA") "C" else trimws(Label_wetgrip)
  safe_class <- normalise_tyre_class(Vehicle_class)  # reuse your alias normaliser
  
  min_val <- dataprep |> filter(Vehicle_class_tbl == safe_class, Class_MinMax == "min", Label_wet_grip_class == safe_label) |> pull(Grip_Index)
  max_val <- dataprep |> filter(Vehicle_class_tbl == safe_class, Class_MinMax == "max", Label_wet_grip_class == safe_label) |> pull(Grip_Index)
  
  cat("🔧 [GripIndex] MATCH — min length:", length(min_val), "| max length:", length(max_val), "\n")
  
  # Fallback if no match
  if (length(min_val) == 0 || length(max_val) == 0) {
    warning("⚠️ GripIndex lookup failed for Label='", safe_label, "' Class='", safe_class, "' — using default 1.0")
    return(list(min = 1.0, max = 1.2))
  }
  
  list(min = as.numeric(min_val), max = as.numeric(max_val))
}