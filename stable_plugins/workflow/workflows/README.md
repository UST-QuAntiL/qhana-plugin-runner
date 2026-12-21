# Workflow plugin for BPMN and Camunda
Plugin: workflows@v0.5.1 ([changelog](#changelog))


## Prerequisites

Python >= 3.9

Celery beat is required in order to run workflow instances and can be started together with the worker with the
`--periodic-scheduler` flag.
For more information see the readme file of the qhana-plugin-runner.


Additionally, [Camunda](https://camunda.com/) BPMN run is needed.

It is recommended to use celery workers with a non-solo pool, e.g., gevent or eventlet.
Set the concurrency flag to allow for multiple celery task instances.

Example with pool, concurrency and celery beat:

```bash
# Run worker
poetry run invoke worker --pool=gevent  --concurrency=10 --periodic-scheduler
```

To model workflows and deploy them you need the [Camunda Modeler](https://camunda.com/download/modeler/).

> [!WARNING]
> Only Camunda version 7 is supported by this plugin!


## Creating workflows

QHAna workflows are standard BPMN workflows with conventions for variables and external task topics.

### Tasks for invoking a Plugin (or a plugin step)

QHAna plugins (and plugin steps) are represented as external **Service Tasks** in the modeler. The name of the task can be chosen freely. For a plugin task, specify `qhana-task` as the topic name and for a plugin step task specify `FIXME` as the topic name. Both tasks must be of type `External`.

![Example Service Task](./docs/service-task.png)

### Variables specifying the QHAna Plugin

The workflow plugin uses the workflow variables available in the task context to figure out which plugin to call and which inputs to give that plugin.
The variables that determine the Plugin are:
- `qhanaPlugin` (string or expression): The plugin identifier (without version).
- `qhanaPluginVersion` (string or expression): A specific plugin version to be used. (optional)
- `qhanaName` (string or expression): The human readable name of a plugin.
- `qhanaDescription` (string or expression): The human readable description of a plugin.

Both `qhanaName` and `qhanaDescription` are optional and only used for documentation purposes.

### Linking Plugin Step Tasks

A plugin step task gets its information on which plugin step to execute from a single variable named `qhanaPluginStep`. This variable must contain data of the following form:

```json
{
    "resultUrl": "str"
    "stepNr": "str|int"
    "href": "str"
}
```

The `resultUrl` refers to the url, where the entire [plugin result](https://qhana-plugin-runner.readthedocs.io/en/latest/plugins.html#processing-plugin-results) object can be obtained.
The `stepNr` is either an integer index into the list of `steps` in the plugin result object (:warning: steps start with index 1), or a string referring to a unique `stepId` of a step in that list.
The `href` refers to the `href` url of the step in question.

### Plugin Output

Every plugin or plugin step task writes its output to a variable called `output`.
This output either contains the [plugin result](https://qhana-plugin-runner.readthedocs.io/en/latest/plugins.html#processing-plugin-results) data, or data for the next open plugin step, that should be consumed by a plugin step task.

To assign the plugin output to a separate variable, e.g., to avoid overriding the variable content, use the output parameters section to specify the new variable.
The varibale assignment type should be set to `String or Expression` and the
variable assignment value field to `${output}`.

![Example Output](./docs/output.png)

The prefix `qoutput.` used in the example is not required, but can be used to specify that this variable is an output of a QHAna plugin.

If the plugin needs additional user inputs (i.e. when a new uncleared step is added
to the steps list of the plugin result) the external task will complete with that
added step as output instead. Every step of a multi-step plugin invocation must be
modeled as an individual external task.

### Input parameters for plugins and plugin steps

A QHAna plugin (or plugin step) may have one or more inputs.
To define inputs in the Camunda modeler, add an entry to the Input Parameters option of the service task.
All variables that specify inputs to the plugin or plugin step endpoint must use the prefix `qinput.` in their variable names.
The part after the last prefix, i.e., after the last dot, will be used as the parameter name.

Simple parameters use string based values.
Use an expression like `${otherVariable}` to assign the value of `otherVariable` to a specific input parameter.

File inputs in QHAna require an URL.
The URL can be provided as a string input using the same mechanism as for simple parameters.
However, to select a file output by a previous plugin, a different syntax is required.
File inputs use the `Map` assignment type.
The map can have the following entries:
- `from`, which specifies the name of a workflow variable, which should contain a plugin result from which we want to use a file.
- `name`, containing a file name or a file name pattern using `*` as a wildcard to select a file matching that name or pattern. (optional)
- `dataType`, containing the datatype of the file that should be used. (optional)
- `contentType`, containing the mimetype of the file that should be used. (optional)

Both `dataType` and `contentType` can use `*/` or `/*` to only specify one half of the mimetype like expression.

The plugin output specified using `from` is filtered to only allow files matching `name`, `dataType`, **and** `contentType`.
The first file after all filters were applied is used as the input value for that parameter.


## Workflow outputs

To mark a variable as workflow output add the prefix `return.`. 

Example:

- `qoutput.someVariable` to `return.qoutput.someVariable`
- `myVariable` to `return.myVariable`

All variables with that prefix will be added to the final workflow output.


## Human Tasks / Workflow Inputs

> [!NOTE]
> Creating a camunda form also works for the start event of a workflow.
> This can reduce the required number of human tasks.

For a workflow inputs from Human Tasks may be required. It is
possible to create a form within the Camunda Modeler that will be displayed
in QHAna to receive the required inputs.

First, add a user task in the Camunda Modeler.

![Example Human Task](./docs/human-task.png)

Within the `Forms` Tab of the user task leave the `Type` to `<none>`. For every
required input add an entry to the `Form Fields` option. 

Set the `ID` to the variable name which will be used in the workflow. The `Type`
option should be set to `string`. 

The `Label` can be set to any value. The label is placed above the text box for the 
input in a QHAna form. `Default Value` is used for the text box for
the input. Both can be left empty, but it is recommended to use the label.

To display a select field within a QHAna form add the prefix `choice::` to the 
`Default Value` field.
Example: `choice:: typeA, typeB, typeC`.

Other form field types: `enum, file_url`

![Example Human Task Form](./docs/human-task-form.png)


## Showing plugin steps as human tasks

Currently, there is no method to show a plugin step to the QHAna user without creating a pair of a human task to specify the step inputs and a QHAna plugin step task to execute the step.
It is planned to extend human tasks such that they can directly be used to show and execute plugin steps.
This would allow the use of plugins that create an arbitrary amount of steps in workflows.


## Exceptions

Service Tasks representing QHAna plugins may throw BPMN exceptions. For this
an error boundary event is added to the service task.

![Example Exceptions](./docs/exceptions.png)

Currently, following exception error codes are supported:

- qhana-unknown-error: An unknown exception occured
- qhana-unprocessable-task-definition-error: The task definition in the workflow could not be processed (e.g. because the topic name was malformed)
- qhana-unprocessable-entity-error: The plugin rejected the inputs as unprocessable
- qhana-plugin-not-found-error: The plugin was not found in the plugin registry
- qhana-unprocessable-plugin-result-error: There was some (technical) error with the result endpoint of the plugin invocation
- qhana-plugin-failure: The plugin result indicates a failure condition


## Example Workflows

You can find examples in the `/bpmn` directory of the workflows plugin to get started.

> [!WARNING]
> The examples also include workflows that were not yet refactored to use the new style of QHAna tasks.
> All external task topics that include a specific plugin ID are indicators of an old style workflow.

## Deploying Workflows

Open the workflow in Camunda Modeler.
This can be your own workflow or one the example workflows.
- click on the rocket icon at the bottom
- enter a deployment name
- set the REST endpoint to the endpoint of Camunda BPMN
  - if you're using the docker setup this would be http://localhost:5018/engine-rest

You can open the Camunda Cockpit in your Browser to see the deployed workflows.
If you're using the docker setup the URL is http://localhost:5018/, username: `demo` and password: `demo`.
Click on the number below `Deployments` or at the top bar on `more` -> `Deployments` to see the deployed workflows.

## Changelog

### v0.6.0
- Refactor sourcecode
- Add better error handling
- Refactor long blocking tasks into repeatable tasks
- Add support for multi step plugins

### v0.5.0
- Preview BPMN diagrams with bpmn.io when completing human tasks
- Extended form field types with enum and file

### v0.4.0
- Support select form fields for QHAna forms

### v0.3.0
- Mark workflow variables as workflow output
- Plugin now terminates with a list of workflow output variables

### v0.2.0

- Use Celery tasks instead of threads
- Added invoke beat command to poetry
