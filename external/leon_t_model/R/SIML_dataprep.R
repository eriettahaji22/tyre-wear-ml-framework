# SIML_dataprep.R — Calculations

# --- 1. LOAD DATA ---
Maneuver_data <- readxl::read_excel(path = local_path, sheet = "Maneuver data")

# --- 2. JOIN BLOCK ---
AllData <-
  Maneuver_data |>
  full_join(readxl::read_excel(path = local_path, sheet = "Sector data")) |>
  cross_join(readxl::read_excel(path = local_path, sheet = "Vehicle data")) |>
  full_join(readxl::read_excel(path = local_path, sheet = "Tyre_data"), relationship = "many-to-many") |>
  full_join(readxl::read_excel(path = local_path, sheet = "Test data")) |>
  mutate(v_wind = ifelse(is.na(v_wind), 0, v_wind))

cat("   ✅ [SIML_dataprep] AllData joined. Rows:", nrow(AllData), "\n")

# --- 3. CONSTANTS ---
Constants <- readxl::read_excel(path = local_path, sheet = "Constants")

# --- 4. LOOKUP TABLES ---
Tyre_Label_table_fuelEff <- readxl::read_excel(
  "data/Tyre_conversion.xlsx",
  sheet = "Label fuel efficiency class",
  skip  = 1
)
Tyre_Label_table_wetgrip <- readxl::read_excel(
  "data/Tyre_conversion.xlsx",
  sheet = "Label wet grip class",
  skip  = 1
)

# --- 5. TYRE LABEL LOOKUP ---
# Use CLEAN_* variables validated in the main loop — NOT raw AllData columns,
# which may contain un-normalised strings from Excel.
tyre_label <- CLEAN_fuel_label   # e.g. "A", "B", "C"
tyre_class <- CLEAN_tyre_class   # e.g. "C1", "C2", "C3"
wet_label  <- CLEAN_wet_label    # e.g. "A", "B", "C"

cat("   🔍 [SIML_dataprep] tyre_label:", tyre_label,
    "| tyre_class:", tyre_class,
    "| wet_label:", wet_label, "\n")

rol <- lookup_RolCoef_Tlabel(
  Label_fuelleff   = tyre_label,
  Vehicle_class    = tyre_class,
  Tyre_Label_table = Tyre_Label_table_fuelEff
)

grip <- lookup_GripIndex_Tlabel(
  Label_wetgrip    = wet_label,
  Vehicle_class    = tyre_class,
  Tyre_Label_table = Tyre_Label_table_wetgrip
)

cat("   🔩 [SIML_dataprep] rol  → min:", rol$min,  "| max:", rol$max,  "\n")
cat("   🔩 [SIML_dataprep] grip → min:", grip$min, "| max:", grip$max, "\n")

if (any(is.na(c(rol$min, rol$max)))) {
  stop("❌ Rolling coefficient lookup failed: Label=", tyre_label, ", Class=", tyre_class)
}
if (length(grip$min) == 0 || length(grip$max) == 0 || any(is.na(c(grip$min, grip$max)))) {
  stop("❌ Grip index lookup failed: WetLabel=", wet_label, ", Class=", tyre_class)
}

# --- 6. INJECT LOOKUP RESULTS INTO AllData ---
AllData <- AllData |> mutate(
  RolCoef_min   = rol$min,
  RolCoef_max   = rol$max,
  GripIndex_min = grip$min,
  GripIndex_max = grip$max
)

cat("   ✅ [SIML_dataprep] RolCoef and GripIndex columns added.\n")

# --- 7. PRE-EXTRACT CONSTANTS ---
mu_min      <- Constants$value[Constants$Name == "x_correct_mu_max_wet2dry_min"]
mu_max      <- Constants$value[Constants$Name == "x_correct_mu_max_wet2dry_max"]
opt_wet_min <- Constants$value[Constants$Name == "optimal_slip_wet_min"]
opt_wet_max <- Constants$value[Constants$Name == "optimal_slip_wet_max"]
opt_dry_min <- Constants$value[Constants$Name == "optimal_slip_dry_min"]
opt_dry_max <- Constants$value[Constants$Name == "optimal_slip_dry_max"]

cat("   🔧 [SIML_dataprep] Constants: mu=[", mu_min, ",", mu_max, "]",
    "slip_dry=[", opt_dry_min, ",", opt_dry_max, "]\n")

# --- 8. MONTE CARLO SAMPLING ---
# switch() requires a scalar — extract Underground value BEFORE mutate()
underground_type <- trimws(as.character(AllData$Underground[1]))
cat("   🔧 [SIML_dataprep] Underground surface:", underground_type, "\n")

if (!underground_type %in% c("Wet asphalt", "Dry asphalt")) {
  stop("❌ Unknown Underground value: '", underground_type, 
       "'. Expected 'Wet asphalt' or 'Dry asphalt'.")
}

# Pre-compute the sampled vectors once (same value applies to all rows)
mu_vec       <- switch(underground_type,
                       "Wet asphalt" = rep(1, n.Runs),
                       "Dry asphalt" = runif(n.Runs, min = mu_min, max = mu_max)
)

slip_vec     <- switch(underground_type,
                       "Wet asphalt" = runif(n.Runs, min = opt_wet_min, max = opt_wet_max),
                       "Dry asphalt" = runif(n.Runs, min = opt_dry_min, max = opt_dry_max)
)

AllData <- AllData |> mutate(
  RolCoef_u                  = list(runif(n.Runs, RolCoef_min,   RolCoef_max)),
  GripIndex_u                = list(runif(n.Runs, GripIndex_min, GripIndex_max)),
  x_correct_mu_max_track_u   = list(mu_vec),
  optimal_slip_ratio_track_u = list(slip_vec)
)

cat("   ✅ [SIML_dataprep] Monte Carlo sampling complete. Rows:", nrow(AllData), "\n")

### end data prep ###
### end data prep ###