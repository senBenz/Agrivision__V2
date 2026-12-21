# AgentOps - Use Cases

## 1. Actors

### Primary Actors
- **Workspace Owner:** Creates and manages workspaces, invites members and manages access.
- **Project Owner:** Creates and configures ML projects.
- **Collaborator:** Participates in project activities and reviews results.

### System Actors
- **Orchestrator:** Coordinates workflows and specialized agents.
- **Data Agent:** Analyzes, validates and preprocesses datasets.
- **Training Agent:** Selects algorithms and trains ML models.
- **QA Agent:** Evaluates model performance and quality.
- **Deployment Agent:** Packages and deploys approved models.

---

## 2. Use Case List

| ID | Use Case | Description |
|---|---|---|
| UC-001 | Create ML Project | Create and configure an ML project inside a workspace. |
| UC-002 | Upload Dataset | Upload and store datasets in the platform. |
| UC-003 | Execute Data Preprocessing | Automatically analyze, validate and preprocess datasets. |
| UC-004 | Train ML Model | Configure and execute model training with human-in-the-loop capabilities. |
| UC-005 | Evaluate Model | Evaluate trained models against predefined quality criteria. |
| UC-006 | Approve Model | Allow users to review and approve or reject a trained model. |
| UC-007 | Deploy Model | Deploy an approved model into a serving environment. |
| UC-008 | Monitor Pipeline | Visualize pipeline execution, agent activities and results. |

---

## 3. Detailed Use Cases

### UC-001: Create ML Project

**Actor:** Workspace Owner, Project Owner.

**Description:**

Users organize their work through workspaces. Each workspace can contain multiple ML projects and support collaboration through member invitations.

When creating a project, the user provides its name and describes the ML problem they want to solve.

**Preconditions:**
- The user is authenticated.
- A workspace already exists or the user creates one.
- The user has permission to create projects.

**Main Flow:**

1. User creates a workspace or selects an existing workspace.
2. User can invite collaborators to the workspace.
3. User creates a new ML project inside the workspace.
4. User provides a project name.
5. User describes the ML problem through a structured project configuration form.
6. User provides the following information:

   - **Problem Description:** Describe the problem they want to solve.
   - **Expected Outcomes:** Explain what they expect from the ML model.
   - **Current Solution:** Describe the existing solution or approach currently being used.
   - **Current Challenges:** Explain the limitations and problems of the current solution.
   - **Algorithm Preference (Optional):** Specify an algorithm if they already know which one they want to use.
   - **Additional Context (Optional):** Provide any additional information that could help the agents understand the project.

7. User chooses whether to specify an algorithm or delegate algorithm selection to the AI agents.
8. User saves the project configuration.
9. The system creates the ML project and associates it with the selected workspace.

**Postconditions:**
- An ML project is created.
- The project is associated with a workspace.
- Project configuration is saved.
- Authorized workspace members can access the project.

---

### UC-002: Upload Dataset

**Actor:** Project Owner, Collaborator.

**Description:**

Users upload the datasets required for their ML project. The platform validates the uploaded files and stores them in MinIO.

**MVP Supported Formats:**
- CSV files.

**Preconditions:**
- An ML project exists.
- The user has permission to upload datasets.

**Main Flow:**

1. User opens the ML project.
2. User selects a dataset file or uploads a folder containing dataset files.
3. The system receives the uploaded files.
4. The system performs initial file validation:
   - File format validation.
   - File size validation.
   - Basic file integrity checks.
5. The system stores the uploaded files in MinIO.
6. The system creates dataset metadata and associates the dataset with the project.
7. The system initializes the ML workflow.
8. The user is redirected to the pipeline monitoring interface.

**Alternative Flow:**

If a file is invalid:
1. The system rejects the invalid file.
2. The system displays an informative error.
3. The user can upload another file.

**Postconditions:**
- Valid datasets are stored in MinIO.
- Dataset metadata is registered.
- The pipeline is initialized.
- The user can visualize the workflow execution.

---

### UC-003: Execute Data Preprocessing

**Actor:** Agent-data, Orchestrator.

**Description:**

After dataset ingestion, AgentOps automatically takes responsibility for dataset analysis and preprocessing.

At this stage, the user does not need to manually perform data preparation.

**Preconditions:**
- A dataset has been successfully uploaded.
- Dataset metadata is available.

**Main Flow:**

1. The orchestrator starts the data preprocessing workflow.
2. The orchestrator invokes Agent-data.
3. Agent-data retrieves the dataset from MinIO.
4. Agent-data analyzes the dataset structure and characteristics.
5. Agent-data identifies data quality issues:
   - Missing values.
   - Duplicate records.
   - Invalid values.
   - Outliers.
   - Inconsistent data types.
6. Agent-data determines appropriate preprocessing operations.
7. Preprocessing tools execute the selected operations.
8. The processed dataset is stored in MinIO.
9. Agent-data generates a data quality and preprocessing report.
10. The orchestrator updates the workflow state and forwards the results to the next stage.

**Alternative Flow:**

If the dataset contains critical problems:
- Agent-data reports the issues.
- The orchestrator pauses the workflow if user intervention is required.
- The user receives an explanation of the problem.

**Postconditions:**
- A processed dataset is available.
- A preprocessing report is generated.
- The workflow can proceed to model training.

---

### UC-004: Train ML Model

**Actor:** Project Owner, Training Agent, Orchestrator.

**Description:**

After data preprocessing, the platform prepares the model training stage.

This stage introduces Human-in-the-Loop capabilities, allowing users to configure training decisions or delegate them to AI agents.

**Preconditions:**
- Data preprocessing has been completed.
- A processed dataset is available.
- Project configuration is available.

**Main Flow:**

1. The orchestrator invokes Agent-train.
2. Agent-train analyzes the project description and processed dataset.
3. The system prepares a training configuration proposal.
4. The user receives available configuration options.

**Human-in-the-Loop Configuration:**

The user can configure:

- **Algorithm Selection:** Select a specific algorithm or allow the agent to choose.
- **Loss Function:** Select a loss function or allow the agent to recommend one.
- **Hyperparameters:** Configure training parameters or delegate their optimization.
- **Training Strategy:** Choose a predefined strategy or allow the agent to determine an appropriate approach.

5. The user reviews and confirms the configuration, or delegates the decisions to Agent-train.
6. Agent-train executes the training process using its available tools.
7. Experiments and metrics are tracked.
8. Trained model artifacts are stored.
9. Agent-train returns the training results to the orchestrator.

**Alternative Flow:**

If the user delegates configuration decisions:
- Agent-train analyzes the problem and dataset.
- The agent selects appropriate candidate algorithms and configurations.
- The orchestrator can request user confirmation when required by the workflow policy.
- Training starts after the required approvals.

**Postconditions:**
- One or more trained models are available.
- Training metrics and experiment metadata are recorded.
- Model artifacts are stored.
- The workflow proceeds to model evaluation.

---

### UC-005: Evaluate Model

**Actor:** QA Agent, Orchestrator.

**Description:**

The QA Agent evaluates trained models to determine whether they satisfy the project's quality requirements.

**Preconditions:**
- At least one trained model is available.
- Evaluation data is available.
- Evaluation criteria are defined.

**Main Flow:**

1. The orchestrator invokes Agent-QA.
2. Agent-QA retrieves the trained models and evaluation data.
3. Agent-QA executes the evaluation process.
4. The system calculates relevant performance metrics.
5. Agent-QA compares the results against quality thresholds.
6. Agent-QA generates an evaluation report.
7. The orchestrator receives the evaluation results.

**Postconditions:**
- Model evaluation metrics are available.
- An evaluation report is generated.
- The model receives an evaluation status.

---

### UC-006: Approve Model

**Actor:** Project Owner, Authorized Collaborator.

**Description:**

Users review the evaluation results and decide whether a model is ready for deployment.

**Preconditions:**
- Model evaluation has been completed.
- An evaluation report is available.

**Main Flow:**

1. The system presents the model evaluation report.
2. The user reviews the metrics and results.
3. The user approves or rejects the model.
4. The system records the decision.
5. The orchestrator updates the pipeline state.

**Alternative Flow:**

If the model is rejected:
- The user can provide a rejection reason.
- The orchestrator can return the workflow to training or request configuration changes.

**Postconditions:**
- The approval decision is recorded.
- An approved model becomes eligible for deployment.

---

### UC-007: Deploy Model

**Actor:** Deployment Agent, Orchestrator.

**Description:**

The Deployment Agent packages and deploys an approved model into the selected serving environment.

**Preconditions:**
- A model has been approved.
- Deployment configuration is available.

**Main Flow:**

1. The orchestrator invokes Agent-deploy.
2. Agent-deploy retrieves the approved model artifact.
3. The agent prepares the serving environment.
4. The deployment tools package the model.
5. The system deploys the model.
6. Health checks are executed.
7. Deployment information is returned to the orchestrator.
8. The system makes deployment information available to the user.

**Postconditions:**
- The model is deployed or a deployment failure is reported.
- Deployment metadata is recorded.
- The model serving endpoint is available when deployment succeeds.

---

### UC-008: Monitor Pipeline

**Actor:** Project Owner, Collaborator.

**Description:**

Users can monitor the entire ML pipeline through a dedicated interface that provides visibility into workflow execution and agent activities.

**Preconditions:**
- An ML pipeline has been initialized.

**Main Flow:**

1. User opens the pipeline monitoring interface.
2. The system displays the workflow graph.
3. The user can visualize each workflow stage.
4. The system displays the current execution status of each agent.
5. The user can inspect agent activities and execution logs.
6. The system updates execution information in real time.
7. The user can inspect errors, generated reports and training metrics.

**Information Displayed:**
- Pipeline execution status.
- Current workflow stage.
- Agent execution status.
- Agent activity logs.
- Execution duration.
- Dataset processing reports.
- Training metrics.
- Evaluation results.
- Deployment status.

**Postconditions:**
- Users have visibility into pipeline execution.
- Workflow activities and results are accessible.
