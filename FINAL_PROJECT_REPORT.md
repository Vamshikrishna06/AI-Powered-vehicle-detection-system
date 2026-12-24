# AI-Powered Vehicle Detection, Tracking and Conversational Traffic Analytics System

## 1. Project Introduction

### 1.1 Problem Statement

Traffic surveillance systems generate large volumes of video that are
difficult to inspect and summarize manually. Operators may need to
identify vehicles, follow their movement, estimate traffic volume,
monitor movement through a region, and review traffic statistics across
multiple camera sequences. Manual analysis is time-consuming and can be
inconsistent, particularly when many frames and sequences must be
examined.

This project implements an end-to-end vehicle intelligence pipeline
using the UA-DETRAC traffic-surveillance dataset. It combines
computer-vision processing with structured analytics storage and a
natural-language interface.

### 1.2 Objectives

The main objectives are to:

-   Detect vehicles in traffic-surveillance frames.
-   Associate detections across frames to form vehicle tracks.
-   Estimate vehicle counts and movement direction using line-crossing
    events.
-   Monitor vehicle entry and exit events relative to a configured image
    region.
-   Demonstrate a parking-space occupancy estimation workflow using
    manually configured polygon regions.
-   Evaluate detection performance against UA-DETRAC annotations.
-   Store generated analytics in a SQLite database.
-   Generate a consolidated JSON analytics report.
-   Provide a conversational interface through which users can ask
    questions about the processed results.

### 1.3 Scope

The implemented pipeline was run on six UA-DETRAC sequences:
`MVI_20011`, `MVI_20012`, `MVI_20032`, `MVI_20033`, `MVI_20034`, and
`MVI_20035`. These sequences contain 4,421 frames in total.

The implementation is a project-level analytics system and not a claim
of official UA-DETRAC benchmark performance. Some modules, particularly
parking occupancy and entry/exit monitoring, use configurable image
regions and should be treated as experimental estimates until validated
against manually labelled event ground truth.

------------------------------------------------------------------------

## 2. Technical Architecture

### 2.1 High-Level Architecture

The system is organized into the following stages:

1.  **Dataset input:** Read image sequences and XML annotations from the
    UA-DETRAC dataset.
2.  **Dataset validation and visualization:** Match image frames to
    annotation frames, validate sequence consistency, and render
    ground-truth bounding boxes for inspection.
3.  **Vehicle detection:** Run a YOLOv8 detector on video frames and
    produce bounding boxes, class labels, and confidence scores.
4.  **Multi-object tracking:** Pass detections to ByteTrack to associate
    vehicles between frames and assign track IDs.
5.  **Traffic event analytics:** Use tracking results to estimate
    line-crossing counts, region entry/exit events, and parking-polygon
    occupancy.
6.  **Evaluation:** Compare detections with ground-truth annotations and
    calculate detection metrics.
7.  **Data persistence:** Import CSV analytics into SQLite using a
    generic record table and JSON payloads.
8.  **Report generation:** Aggregate the stored records into a JSON
    traffic analytics report.
9.  **Conversational interface:** Resolve supported question categories
    against database records and optionally use OpenRouter to phrase the
    returned results.

### 2.2 Component Interaction

``` text
UA-DETRAC Images + XML Annotations
                 |
                 v
       Dataset Loader / Validator
                 |
                 v
          YOLOv8 Detection
                 |
                 v
          ByteTrack Tracking
                 |
       +---------+----------+
       |         |          |
       v         v          v
    Counting  Entry/Exit  Parking
       |         |          |
       +---------+----------+
                 |
                 v
       Evaluation and CSV Outputs
                 |
                 v
         SQLite Analytics DB
                 |
          +------+------+
          |             |
          v             v
    JSON Report    Chatbot Query Logic
                        |
                        v
                 OpenRouter (optional)
                        |
                        v
                 User Response
```

### 2.3 Project Organization

The principal source directories are:

  -----------------------------------------------------------------------
  Directory                           Responsibility
  ----------------------------------- -----------------------------------
  `src/dataset/`                      Dataset loading, XML parsing,
                                      validation, and visualization

  `src/detection/`                    Vehicle detection components

  `src/tracking/`                     Tracking components

  `src/counting/`                     Vehicle line-crossing counting
                                      logic

  `src/entry_exit/`                   Region-based entry/exit monitoring

  `src/parking/`                      Parking occupancy estimation

  `src/analytics/`                    Aggregation of analytics records

  `src/database/`                     SQLite schema and repository
                                      functions

  `src/chatbot/`                      Database-grounded conversational
                                      assistant

  `scripts/`                          Dataset inspection, evaluation,
                                      tracking, counting, and analytics
                                      scripts

  `outputs/`                          Generated videos, CSV files,
                                      reports, and database
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## 3. Technology Stack

  -----------------------------------------------------------------------
  Technology              Role                    Reason for selection
  ----------------------- ----------------------- -----------------------
  Python                  Main implementation     Broad computer-vision
                          language                and data-processing
                                                  ecosystem

  YOLOv8 (Ultralytics)    Object detection        Provides a practical
                                                  pretrained detector and
                                                  inference interface

  ByteTrack               Multi-object tracking   Associates detections
                                                  across frames without
                                                  requiring a separate
                                                  appearance embedding
                                                  model

  OpenCV                  Image/video processing  Supports frame reading,
                          and visualization       drawing, video writing,
                                                  and geometric
                                                  operations

  UA-DETRAC XML parser    Annotation ingestion    Reads the dataset's
                                                  frame-wise ground-truth
                                                  vehicle annotations

  Pandas / CSV processing Structured output and   Convenient for tabular
                          aggregation             analytics and report
                                                  generation

  SQLite                  Local analytics         Lightweight, serverless
                          database                persistence suitable
                                                  for a single-machine
                                                  project

  JSON                    Flexible record payload Preserves source CSV
                          and report format       fields and supports
                                                  structured chatbot
                                                  context

  Streamlit               Conversational web      Enables a lightweight
                          interface               interactive Python
                                                  application

  OpenAI Python SDK with  LLM access              Provides an
  OpenRouter endpoint                             OpenAI-compatible
                                                  client interface to
                                                  models available
                                                  through OpenRouter

  python-dotenv           Configuration           Loads API keys and
                                                  settings from
                                                  environment variables

  PowerShell              Windows command-line    Used to create files,
                          workflow                install dependencies,
                                                  and execute project
                                                  modules
  -----------------------------------------------------------------------

### 3.1 Detector Classes

The YOLOv8 COCO model uses the vehicle-related class IDs configured in
the project: car (`2`), motorcycle (`3`), bus (`5`), and truck (`7`).
The COCO model does not provide a separate van class. Therefore,
detector classes and UA-DETRAC annotation categories are not identical.

------------------------------------------------------------------------

## 4. Dataset Understanding

### 4.1 UA-DETRAC Dataset

UA-DETRAC is a vehicle-detection and tracking dataset consisting of
traffic-surveillance video sequences and associated annotations. The
project uses image sequences and XML annotations to validate detections
and evaluate the detector.

### 4.2 Dataset Structure

The relevant local structure is:

``` text
data/
└── raw/
    ├── images/
    │   ├── MVI_20011/
    │   ├── MVI_20012/
    │   ├── MVI_20032/
    │   ├── MVI_20033/
    │   ├── MVI_20034/
    │   └── MVI_20035/
    └── annotations/
        └── DETRAC-Train-Annotations-XML/
            └── DETRAC-Train-Annotations-XML/
                └── *.xml
```

The six processed image sequences contain:

  Sequence         Frames
  ----------- -----------
  MVI_20011           664
  MVI_20012           936
  MVI_20032           437
  MVI_20033           784
  MVI_20034           800
  MVI_20035           800
  **Total**     **4,421**

The inspected training annotation directory contained 60 XML files.

### 4.3 Annotation Structure

The XML parser reads frame-level annotations and vehicle targets. Each
target includes a bounding box and attributes such as:

-   `vehicle_type`
-   `orientation`
-   `speed`
-   `trajectory_length`
-   `truncation_ratio`

The parser also reads the `ignored_region` element and its boxes. The
annotation categories observed in the inspected training XML files were:

  UA-DETRAC category     Target elements
  -------------------- -----------------
  car                            503,853
  van                             57,051
  bus                             33,651
  others                           3,726
  **Total**                  **598,281**

These are counts across the 60 inspected XML files, not just the six
image sequences used in the reported evaluation.

### 4.4 Preprocessing and Validation

The implemented dataset workflow:

1.  Locates image sequences and corresponding XML files.
2.  Parses XML frame numbers, target IDs, bounding boxes, and
    attributes.
3.  Checks that image and annotation frame counts match for each
    selected sequence.
4.  Validates all six selected sequences.
5.  Draws ground-truth bounding boxes on sample frames to visually
    inspect annotation alignment.

All six selected sequences passed the implemented image/XML frame-count
validation. Preview images showed ground-truth bounding boxes.

### 4.5 Dataset and Class Mapping Considerations

UA-DETRAC categories include car, van, bus, and others. The pretrained
COCO detector's selected vehicle classes include car, motorcycle, bus,
and truck. These label spaces differ. The class-aware evaluation
reported in this project evaluates car and bus only; it does not provide
a complete four-category UA-DETRAC benchmark evaluation.

------------------------------------------------------------------------

## 5. Implementation Details

### 5.1 Vehicle Detection

The project uses the pretrained YOLOv8 nano model (`yolov8n.pt`) through
Ultralytics. The detector processes frames and produces bounding boxes,
confidence scores, and class IDs. The configured confidence threshold
for the reported inference and tracking runs was `0.35`, with image size
`640` in the tracking workflow.

The detector's selected COCO vehicle classes are car, motorcycle, bus,
and truck. Detection outputs are saved for inspection and are
subsequently used by the tracking and evaluation stages.

### 5.2 Vehicle Tracking

ByteTrack is used to associate detections across successive frames. The
tracker assigns IDs to detections that it associates as the same object
over time.

The six sequences produced:

  Sequence         Frames   Tracked detections   Unique track IDs observed
  ----------- ----------- -------------------- ---------------------------
  MVI_20011           664                9,320                          99
  MVI_20012           936               12,640                         124
  MVI_20032           437                4,596                          59
  MVI_20033           784                9,817                          89
  MVI_20034           800               13,017                         124
  MVI_20035           800               14,896                         124
  **Total**     **4,421**           **64,286**                     **619**

The outputs include per-sequence tracked videos and CSV files containing
frame number, image name, track ID, class ID, class name, confidence,
and bounding-box coordinates.

A track ID is an algorithmic association, not a verified real-world
vehicle identity. Track fragmentation and ID switches may cause one
vehicle to receive more than one ID.

### 5.3 Vehicle Counting

The counting workflow uses tracked vehicle positions and a configured
virtual line. A crossing event is recorded when a tracked vehicle
crosses the line according to the counter's direction logic. Events are
written to CSV and summarized by sequence and vehicle class.

  Sequence      Total counted   Downward   Upward
  ----------- --------------- ---------- --------
  MVI_20011                26         25        1
  MVI_20012                27         27        0
  MVI_20032                 5          2        3
  MVI_20033                22          3       19
  MVI_20034                34         15       19
  MVI_20035                56         31       25
  **Total**           **170**    **103**   **67**

Class totals were 155 cars, 9 buses, 1 motorcycle, and 5 trucks. These
are system-generated crossing counts, not independently verified
ground-truth traffic counts.

### 5.4 Entry/Exit Monitoring

The implemented entry/exit workflow uses a central image region of
interest (ROI). The ROI was configured approximately from 15% to 85% of
the image width and height. For each tracked bounding box, the system
uses its center point to determine whether it is inside or outside the
ROI. A transition between outside and inside is classified as an entry;
the reverse transition is classified as an exit.

Reported results:

  Measure               Result
  ------------------- --------
  Total events             499
  Entry events             243
  Exit events              256
  Car events               474
  Bus events                15
  Motorcycle events          1
  Truck events               9

This is a generic ROI transition monitor. It does not represent a
calibrated physical gate or road entrance/exit unless the ROI is
configured to correspond to that real-world boundary. Track
fragmentation can also create duplicate or misleading events.

### 5.5 Parking Occupancy Estimation

The parking workflow allows a user to draw a parking-space polygon on
the first frame of each sequence. It then checks whether tracked vehicle
bounding boxes overlap the configured polygon. A slot is treated as
occupied when the overlap ratio reaches the configured threshold of 20%.

The run configured one polygon per sequence, for six configured spaces
in total. The consolidated report showed an average occupancy value of
87.49% and a maximum of one occupied space.

The sequence-level results previously observed included:

-   `MVI_20034`: one configured slot, average occupancy 97.88%, 13
    occupancy state changes.
-   `MVI_20035`: one configured slot, average occupancy 94.12%, 65
    occupancy state changes.

**Important limitation:** UA-DETRAC is a road-traffic surveillance
dataset rather than a dedicated parking-lot dataset. The selected
polygons and overlap rule are experimental. A vehicle passing through or
overlapping a polygon can be classified as occupying it. The reported
occupancy percentage should not be interpreted as validated parking
utilization.

### 5.6 Detection Evaluation

The project implemented both a preliminary class-agnostic evaluation and
a class-aware car/bus evaluation.

The preliminary class-agnostic evaluation used IoU 0.50 and a fixed
confidence threshold of 0.35:

  Metric              Result
  ----------------- --------
  True positives      35,051
  False positives     30,513
  False negatives      9,932
  Precision           53.46%
  Recall              77.92%
  F1                  63.41%

The custom class-aware evaluation reported:

  Class                           AP@0.50   mAP@0.50:0.95   Precision   Recall       F1
  -------------------------- ------------ --------------- ----------- -------- --------
  Car                              68.59%          47.22%      51.50%   78.48%   62.19%
  Bus                              88.07%          59.70%      97.15%   77.39%   86.16%
  **Two-class overall AP**     **78.33%**      **53.46%**         ---      ---      ---

The class-aware evaluation excludes van and others. Its overall
two-class AP is not directly interchangeable with the separate
class-agnostic AP result.

The six-sequence class-agnostic mAP@0.50:0.95 was 47.86%. The reported
AP calculations are custom project evaluations, not official UA-DETRAC
benchmark results. The evaluation has known limitations: ignored-region
handling is not benchmark-equivalent, only six sequences were used, and
class mapping differs from the dataset taxonomy.

### 5.7 Conversational Chatbot

The chatbot is implemented in `src/chatbot/assistant.py` and is exposed
through a Streamlit interface in the project root (`app.py`).

The current assistant:

1.  Receives a natural-language question.
2.  Classifies it into supported analytics categories using keyword
    rules.
3.  Retrieves the relevant record types through the SQLite repository
    functions.
4.  Computes or assembles the requested result in Python.
5.  Sends the question and database-derived JSON payload to OpenRouter
    for natural-language phrasing when an API key is configured.
6.  Falls back to displaying the database result if OpenRouter is not
    configured or the request fails.

Supported categories include vehicle counting, tracking, entry/exit,
parking, and detection evaluation. Example questions include:

-   How many vehicles were counted?
-   Show tracking statistics.
-   What are the entry and exit statistics?
-   What is the average parking occupancy?
-   What is the overall mAP?
-   Compare car and bus detection performance.

The current implementation uses predefined question categories and does
not generate arbitrary SQL from the LLM. Questions outside the supported
categories may return a general analytics overview. This is a
controlled, database-grounded approach, but it is not yet a
general-purpose semantic query engine.

------------------------------------------------------------------------

## 6. Database Design

### 6.1 Database Technology

SQLite is used to store processed analytics locally in:

``` text
outputs/traffic_analytics.db
```

The database is created and accessed by functions in
`src/database/repository.py`. The schema is defined in
`src/database/schema.sql`.

### 6.2 Tables

The current schema contains two tables.

#### `analytics_records`

  Column           Purpose
  ---------------- --------------------------------------------------
  `id`             Auto-incrementing primary key
  `dataset`        Dataset identifier, populated as `UA-DETRAC`
  `record_type`    Identifies the kind of imported analytics record
  `sequence`       Sequence name, when available
  `frame_number`   Frame number when present in the source row
  `payload_json`   Original CSV row serialized as JSON
  `imported_at`    Import timestamp

Indexes are created for `record_type`, `sequence`, and `frame_number` to
support common filtering operations.

#### `import_batches`

  Column            Purpose
  ----------------- -----------------------------------
  `id`              Auto-incrementing primary key
  `source_file`     CSV file path used for the import
  `record_type`     Type of data imported
  `rows_imported`   Number of rows imported
  `imported_at`     Import timestamp

### 6.3 Storage Approach and Relationships

The repository imports CSV rows into `analytics_records`. Each row is
stored as a JSON payload together with its dataset, record type,
sequence, and optional frame number. `import_batches` records the source
file and number of rows imported for each import operation.

The schema does not define a relational foreign key between these
tables. The relationship is operational: each batch describes an import
operation that inserted records of a given type. The current design
favors flexible ingestion of different CSV schemas over a fully
normalized domain model.

The repository exposes functions to initialize the database, import CSV
files, retrieve records by record type and optional sequence, count
records by type, and clear imported analytics records.

### 6.4 Imported Record Types

The successful build reported these database record counts:

  Record type                    Rows
  -------------------------- --------
  `classwise_ap`                    3
  `classwise_metrics`               2
  `confusion_matrix`                3
  `counting_events`               170
  `counting_summary`                6
  `entry_exit_events`             499
  `entry_exit_summary`              6
  `map_evaluation_summary`          7
  `parking_events`                170
  `parking_frames`              4,421
  `parking_summary`                 6
  `sequence_classwise`             12
  `tracking_details`           64,286
  `tracking_summary`                6

The JSON payload design preserves source columns without requiring a
separate SQL table for every CSV format. A future production version
could normalize frequently queried entities and introduce explicit
batch-to-record identifiers and uniqueness constraints.

------------------------------------------------------------------------

## 7. LLM Integration

### 7.1 OpenRouter Connection

The chatbot uses the OpenAI Python SDK with the OpenRouter-compatible
API base URL:

``` text
https://openrouter.ai/api/v1
```

Configuration is loaded from environment variables, including:

-   `OPENROUTER_API_KEY`
-   `OPENROUTER_MODEL`

The API key is kept outside source code in a local `.env` file. It
should not be committed to the GitHub repository.

### 7.2 Question Processing and Retrieval

The current question-processing flow is:

1.  The user enters a question in the Streamlit chat interface.
2.  The assistant applies keyword-based routing to select an analytics
    category.
3.  The assistant calls repository functions to retrieve records from
    SQLite.
4.  Python aggregates the retrieved records into a structured JSON
    payload.
5.  The payload and original question are sent to the configured
    OpenRouter model.
6.  The model is instructed to explain only the supplied database result
    and not invent figures or execute SQL.
7.  If the API call fails, the application displays the database-derived
    JSON instead.

### 7.3 Grounding and Safety

The LLM is used as a response-phrasing layer rather than as the source
of numerical truth. Metric calculations and record retrieval are
performed by application code. The model is explicitly instructed not to
generate or execute SQL and not to invent missing values.

This design reduces the risk of unsupported numerical answers. It does
not eliminate all LLM risks: generated explanations should still be
checked against the structured payload, especially for ambiguous
questions or unusually phrased comparisons.

### 7.4 Current Limitations

-   Intent recognition is based on keyword rules, not a trained
    classifier or full semantic parser.
-   Only predefined analytics categories are supported.
-   Sequence-specific filtering and arbitrary multi-condition queries
    require further implementation.
-   The LLM requires a valid OpenRouter API key and an available model
    for natural-language phrasing.
-   When the LLM is unavailable, the assistant falls back to JSON output
    rather than a fully formatted natural-language response.

------------------------------------------------------------------------

## 8. Challenges Faced

### 8.1 Dataset and Annotation Handling

The dataset was supplied in multiple archives and nested directories.
Correctly locating image sequences and XML annotation files, and
matching frame numbers, was necessary before model evaluation could be
trusted.

### 8.2 Windows Command-Line Differences

Some setup instructions commonly used on Linux or macOS, such as
`source .venv/bin/activate`, do not work in Windows PowerShell. Python
source code also cannot be pasted directly as PowerShell commands.

### 8.3 Python Package Imports

Running a script directly can cause package imports such as
`from src...` to fail. Package initializer files also contained imports
for class names that were not present in the updated function-based
modules.

### 8.4 Tracker Dependency

The first ByteTrack run reported that the `lap` dependency was missing.
Ultralytics attempted to install the dependency automatically, after
which tracking continued.

### 8.5 Dataset and Detector Label Mismatch

UA-DETRAC and COCO use different class taxonomies. In particular, the
selected COCO vehicle classes do not include a separate van class. This
complicates direct class-by-class evaluation.

### 8.6 Evaluation Interpretation

A single precision/recall/F1 result does not describe all detector
behavior. AP and mAP are calculated across confidence and/or IoU
thresholds and must be distinguished from metrics calculated at one
fixed confidence threshold. Custom evaluation choices also differ from
official benchmark protocols.

### 8.7 Tracking and Event Reliability

Tracking IDs can fragment or switch between vehicles. Counting and
entry/exit events derived from these IDs can consequently be duplicated
or missed.

### 8.8 Parking Dataset Suitability

The selected UA-DETRAC footage is intended for road traffic
surveillance, not dedicated parking occupancy measurement. Drawing one
polygon per sequence and using bounding-box overlap provides a
demonstration of the workflow, but does not establish accurate parking
utilization.

### 8.9 Analytics and Database Integration

The database and analytics code evolved from earlier project modules.
Some package initializers still expected class-based interfaces while
the new implementation exposed module-level functions. The chatbot also
initially expected `Analytics` and `Repository` classes that were not
aligned with the function-based repository implementation.

### 8.10 External LLM Availability

OpenRouter calls may fail because of missing or invalid API keys,
provider availability, model routing, rate limits, or network errors.
The application therefore needs a deterministic fallback that still
exposes the database result.

------------------------------------------------------------------------

## 9. Problem Resolution

  ----------------------------------------------------------------------------------
  Challenge                           Investigation and resolution
  ----------------------------------- ----------------------------------------------
  Image/XML alignment                 Implemented XML parsing and sequence
                                      validation; checked all six selected sequences
                                      and visually inspected annotation previews.

  PowerShell command errors           Used Windows-compatible activation and
                                      execution commands. Python files were edited
                                      in Notepad and executed with `python -m`.

  `src` import errors                 Executed project scripts as modules from the
                                      repository root, for example
                                      `python -m scripts.build_traffic_analytics`.

  Missing `lap` dependency            Allowed the Ultralytics tracking dependency
                                      installation to complete, then reran tracking
                                      successfully.

  Stale package imports               Replaced obsolete package-level imports in
                                      `src/database/__init__.py` and made
                                      `src/analytics/__init__.py` a minimal package
                                      initializer.

  Analytics report integration        Aligned the build process with the
                                      function-based repository and analytics
                                      implementation. The build completed and
                                      generated the JSON report and SQLite database.

  Chatbot class/function mismatch     Reworked the chatbot to use the repository's
                                      `get_records()` function and a local
                                      `Analytics` class, instead of importing a
                                      nonexistent `Repository` class.

  OpenRouter failure risk             Added a fallback path that returns the
                                      structured database result when the LLM is not
                                      configured or unavailable.

  Metric confusion                    Reported fixed-threshold precision/recall/F1
                                      separately from AP and mAP results.

  Parking and ROI uncertainty         Documented the region-based assumptions and
                                      the need for calibration and manual validation
                                      rather than treating these event estimates as
                                      ground truth.
  ----------------------------------------------------------------------------------

------------------------------------------------------------------------

## 10. Testing and Evaluation

### 10.1 Dataset Validation Tests

  -----------------------------------------------------------------------
  Test                    Expected behavior       Observed result
  ----------------------- ----------------------- -----------------------
  Discover six selected   All six sequence        Passed
  image sequences         directories found       

  Match image and XML     Counts match for each   Passed
  frame counts            selected sequence       

  Parse XML target        Frame targets and       Passed
  annotations             bounding boxes are      
                          available               

  Render annotation       Ground-truth boxes      Passed
  previews                align with inspected    
                          images                  
  -----------------------------------------------------------------------

### 10.2 Detection Tests

The YOLOv8 detector was loaded successfully and run on selected frames.
Prediction images were generated in `outputs/yolo_predictions/` and
inspected.

The full evaluation workflow processed 4,421 frames across the six
selected sequences.

### 10.3 Tracking Tests

  Test                              Result
  --------------------------------- ---------------------------------
  Process all six sequences         Passed
  Generate tracked videos           Generated for all six sequences
  Generate track CSV files          Generated for all six sequences
  Total frames processed            4,421
  Total tracked detections          64,286
  Total unique track IDs observed   619

### 10.4 Counting Tests

  Test                       Result
  ------------------------ --------
  Total counted vehicles        170
  Downward crossings            103
  Upward crossings               67
  Cars                          155
  Buses                           9
  Motorcycles                     1
  Trucks                          5

The per-sequence totals sum to 170. These results validate that the
pipeline generated and aggregated events; independent ground-truth event
validation was not performed.

### 10.5 Entry/Exit Tests

  Test             Result
  -------------- --------
  Total events        499
  Entries             243
  Exits               256

The workflow generated per-sequence event CSV files and annotated
videos. The central ROI is a configurable demonstration region and has
not been validated as a real gate boundary.

### 10.6 Parking Tests

  Test                               Result
  -------------------------------- --------
  Sequences processed                     6
  Configured parking polygons             6
  Frames processed                    4,421
  Consolidated average occupancy     87.49%
  Maximum occupied spaces                 1

The output was generated successfully. Because the source footage is not
a dedicated parking dataset and the polygons were manually configured,
the occupancy values are experimental rather than validated accuracy
measurements.

### 10.7 Detection Evaluation Results

#### Preliminary class-agnostic fixed-threshold evaluation

  Metric        Result
  ----------- --------
  Precision     53.46%
  Recall        77.92%
  F1            63.41%
  TP            35,051
  FP            30,513
  FN             9,932

#### Class-agnostic AP

  Metric            Result
  --------------- --------
  AP@0.50           69.53%
  mAP@0.50:0.95     47.86%

#### Custom car/bus class-aware evaluation

  Class                    AP@0.50   mAP@0.50:0.95   Precision   Recall       F1
  ---------------------- --------- --------------- ----------- -------- --------
  Car                       68.59%          47.22%      51.50%   78.48%   62.19%
  Bus                       88.07%          59.70%      97.15%   77.39%   86.16%
  Two-class overall AP      78.33%          53.46%         ---      ---      ---

These are results from the implemented custom evaluation on six
sequences. They should not be presented as official UA-DETRAC benchmark
scores.

### 10.8 Database Integration Test

The analytics build completed successfully and reported the following
record counts:

  Record type                  Imported rows
  -------------------------- ---------------
  `counting_summary`                       6
  `counting_events`                      170
  `tracking_summary`                       6
  `tracking_details`                  64,286
  `entry_exit_summary`                     6
  `entry_exit_events`                    499
  `parking_summary`                        6
  `parking_frames`                     4,421
  `parking_events`                       170
  `map_evaluation_summary`                 7
  `classwise_ap`                           3
  `classwise_metrics`                      2
  `sequence_classwise`                    12
  `confusion_matrix`                       3

The build generated:

``` text
outputs/traffic_analytics_report.json
outputs/traffic_analytics.db
```

The terminal reported `DATABASE BUILD COMPLETED SUCCESSFULLY`.

### 10.9 Chatbot Functional Test

A database-grounded counting question was tested:

**Question:** "How many vehicles were counted?"

**Expected and observed result:**

-   Total vehicles counted: 170
-   Cars: 155
-   Buses: 9
-   Motorcycles: 1
-   Trucks: 5
-   Downward events: 103
-   Upward events: 67
-   Sequences: 6

The response also correctly distinguished counting totals from AP/mAP,
precision, recall, and F1, noting that those metrics cannot be derived
from vehicle counts alone.

### 10.10 Output Artifacts

Key generated outputs include:

  -----------------------------------------------------------------------------
  Output                              Location
  ----------------------------------- -----------------------------------------
  YOLO prediction images              `outputs/yolo_predictions/`

  Tracking videos and CSVs            `outputs/tracking/`

  Counting videos and event CSVs      `outputs/counting/`

  Entry/exit videos and event CSVs    `outputs/entry_exit/`

  Parking videos and occupancy CSVs   `outputs/parking/`

  Evaluation reports and CSVs         `outputs/evaluation/`

  Consolidated analytics report       `outputs/traffic_analytics_report.json`

  SQLite database                     `outputs/traffic_analytics.db`
  -----------------------------------------------------------------------------

------------------------------------------------------------------------

## 11. Limitations and Future Enhancements

The following improvements are recommended before treating the system as
a production traffic-management solution:

1.  **Tracking evaluation:** Add identity-aware metrics such as IDF1,
    MOTA, and HOTA using an appropriate ground-truth tracking protocol.
2.  **Detector evaluation:** Align detector and dataset class
    taxonomies, handle ignored regions according to the official
    protocol, and evaluate more sequences.
3.  **Counting validation:** Compare line-crossing events with manually
    verified crossing annotations and tune line placement and
    de-duplication logic.
4.  **Entry/exit calibration:** Configure ROIs to match actual road
    boundaries or gates and validate events against labelled
    observations.
5.  **Parking validation:** Use a dedicated parking dataset, define
    multiple real parking-space polygons, and compare predicted
    occupancy with labelled slot states.
6.  **Chatbot intent handling:** Replace keyword-only routing with a
    more robust intent parser and support sequence-specific filters and
    multi-part questions.
7.  **Database design:** Add import identifiers, uniqueness constraints,
    stronger data validation, and normalized tables for high-volume
    queries.
8.  **LLM reliability:** Add response validation, structured output,
    logging, timeouts, and tests for unsupported or ambiguous questions.
9.  **Security:** Keep API keys in environment variables, exclude `.env`
    from version control, and avoid exposing unrestricted database
    access to the LLM.
10. **Deployment:** Package the application with reproducible dependency
    versions and provide a documented setup and launch procedure.

------------------------------------------------------------------------

## 12. Conclusion

The project implements an end-to-end vehicle intelligence workflow over
six UA-DETRAC image sequences. It combines YOLOv8 detection, ByteTrack
tracking, line-crossing vehicle counting, ROI-based entry/exit
monitoring, experimental parking occupancy estimation, custom detection
evaluation, SQLite persistence, JSON report generation, and a
conversational analytics interface.

The implemented pipeline processed 4,421 frames, generated 64,286
tracked detections, observed 619 track IDs, and recorded 170
vehicle-counting events and 499 entry/exit events. The analytics
database and consolidated JSON report were generated successfully. The
chatbot was tested with a vehicle-counting question and returned the
database-derived total and class breakdown.

The results demonstrate an integrated computer-vision and analytics
prototype. The documented evaluation and module limitations should be
considered when interpreting the metrics or extending the implementation
to real-world traffic and parking operations.
