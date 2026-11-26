// Copyright (C) 2021 Ikomia SAS
// Contact: https://www.ikomia.com
//
// This file is part of the Ikomia API libraries.
//
// This program is free software; you can redistribute it and/or
// modify it under the terms of the GNU Lesser General Public
// License as published by the Free Software Foundation; either
// version 3 of the License, or (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public License
// along with this program; if not, write to the Free Software Foundation,
// Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301, USA.

#include "CMlflowTrainTask.h"
#include <QDateTime>
#include "UtilsTools.hpp"

using namespace boost::python;

CMlflowTrainTask::CMlflowTrainTask(): CDnnTrainTask()
{
    m_pParam = std::make_shared<CWorkflowTaskParam>();
    initMlFlow();
}

CMlflowTrainTask::CMlflowTrainTask(const std::string &name): CDnnTrainTask(name)
{
    m_pParam = std::make_shared<CWorkflowTaskParam>();
    initMlFlow();
}

CMlflowTrainTask::CMlflowTrainTask(const std::string &name, const std::shared_ptr<CWorkflowTaskParam> &pParam): CDnnTrainTask(name, pParam)
{
    initMlFlow();
}

void CMlflowTrainTask::beginTaskRun()
{
    CDnnTrainTask::beginTaskRun();

    try
    {
        CPyEnsureGIL gil;
        object mlflow = import("mlflow");
        mlflow.attr("end_run")();

        // Experiment may have been deleted from the MLflow UI since last run
        if(m_experimentId.empty() || !isExperimentActive())
        {
            createExperiment();
            if(m_experimentId.empty())
                return;
        }

        dict kwargs;
        kwargs["experiment_id"] = str(m_experimentId);
        kwargs["run_name"] = str(m_name);
        mlflow.attr("start_run")(*tuple(), **kwargs);

        auto paramPtr = std::static_pointer_cast<CWorkflowTaskParam>(m_pParam);
        logParams(paramPtr->m_cfg);
    }
    catch(error_already_set&)
    {
        //Not a critical error
        Utils::print(Utils::Python::handlePythonException(), QtWarningMsg);
    }
}

void CMlflowTrainTask::endTaskRun()
{
    CDnnTrainTask::endTaskRun();

    try
    {
        CPyEnsureGIL gil;
        object mlflow = import("mlflow");
        mlflow.attr("end_run")();
    }
    catch(error_already_set&)
    {
        //Not a critical error
        Utils::print(Utils::Python::handlePythonException(), QtWarningMsg);
    }
}

void CMlflowTrainTask::logParam(const std::string &key, int value)
{
    if(m_experimentId.empty())
        return;

    try
    {
        CPyEnsureGIL gil;
        str strKey(key);
        object mlflow = import("mlflow");
        mlflow.attr("log_param")(strKey, value);
    }
    catch(error_already_set&)
    {
        //Not a critical error
        Utils::print(Utils::Python::handlePythonException(), QtWarningMsg);
    }
}

void CMlflowTrainTask::logParam(const std::string &key, float value)
{
    if(m_experimentId.empty())
        return;

    try
    {
        CPyEnsureGIL gil;
        str strKey(key);
        object mlflow = import("mlflow");
        mlflow.attr("log_param")(strKey, value);
    }
    catch(error_already_set&)
    {
        //Not a critical error
        Utils::print(Utils::Python::handlePythonException(), QtWarningMsg);
    }
}

void CMlflowTrainTask::logParam(const std::string &key, const std::string &value)
{
    if(m_experimentId.empty())
        return;

    try
    {
        CPyEnsureGIL gil;
        str strKey(key);
        str strValue(value);
        object mlflow = import("mlflow");
        mlflow.attr("log_param")(strKey, strValue);
    }
    catch(error_already_set&)
    {
        //Not a critical error
        Utils::print(Utils::Python::handlePythonException(), QtWarningMsg);
    }
}

void CMlflowTrainTask::logParams(const UMapString &params)
{
    if(m_experimentId.empty())
        return;

    try
    {
        CPyEnsureGIL gil;
        dict pyParams;

        for(auto it=params.begin(); it!=params.end(); ++it)
        {
            str key(it->first);
            str value(it->second);
            pyParams[key] = value;
        }

        object mlflow = import("mlflow");
        mlflow.attr("log_params")(pyParams);
    }
    catch(error_already_set&)
    {
        //Not a critical error
        Utils::print(Utils::Python::handlePythonException(), QtWarningMsg);
    }
}

void CMlflowTrainTask::logMetric(const std::string &key, float value, int step)
{
    if(m_experimentId.empty())
        return;

    try
    {
        CPyEnsureGIL gil;
        str strKey(key);
        object mlflow = import("mlflow");
        mlflow.attr("log_metric")(strKey, value, step);
    }
    catch(error_already_set&)
    {
        //Not a critical error
        Utils::print(Utils::Python::handlePythonException(), QtWarningMsg);
    }
}

void CMlflowTrainTask::logMetrics(const std::map<std::string, float> &metrics, int step)
{
    if(m_experimentId.empty())
        return;

    try
    {
        CPyEnsureGIL gil;
        dict pyMetrics;

        for(auto it=metrics.begin(); it!=metrics.end(); ++it)
        {
            str key(it->first);
            pyMetrics[key] = it->second;
        }

        object mlflow = import("mlflow");
        mlflow.attr("log_metrics")(pyMetrics, step);
    }
    catch(error_already_set&)
    {
        //Not a critical error
        Utils::print(Utils::Python::handlePythonException(), QtWarningMsg);
    }
}

void CMlflowTrainTask::logArtifact(const std::string &path)
{
    if(m_experimentId.empty())
        return;

    try
    {
        CPyEnsureGIL gil;
        str strPath(path);
        object mlflow = import("mlflow");
        mlflow.attr("log_artifact")(strPath);
    }
    catch(error_already_set&)
    {
        //Not a critical error
        Utils::print(Utils::Python::handlePythonException(), QtWarningMsg);
    }
}

void CMlflowTrainTask::logArtifacts(const std::string &folderPath)
{
    if(m_experimentId.empty())
        return;

    try
    {
        CPyEnsureGIL gil;
        str strPath(folderPath);
        object mlflow = import("mlflow");
        mlflow.attr("log_artifacts")(strPath);
    }
    catch(error_already_set&)
    {
        //Not a critical error
        Utils::print(Utils::Python::handlePythonException(), QtWarningMsg);
    }
}

void CMlflowTrainTask::initMlFlow()
{
    try
    {
        CPyEnsureGIL gil;

        // Check mlflow server: started with SQLite backend store (and migrated from file store if needed)
        object monitoring = import("ikomia.dnn.monitoring");
        monitoring.attr("check_mlflow_server")();

        object mlflow = import("mlflow");
        mlflow.attr("set_tracking_uri")(Utils::MLflow::getTrackingURI());
    }
    catch(error_already_set&)
    {
        //Not a critical error
        Utils::print(Utils::Python::handlePythonException(), QtWarningMsg);
    }
}

void CMlflowTrainTask::createExperiment()
{
    // GIL must be held by caller
    m_experimentId.clear();

    try
    {
        auto name = "experiment_" + QDateTime::currentDateTime().toString(Qt::ISODate).toStdString();
        object mlflow = import("mlflow");
        m_experimentId = extract<std::string>(str(mlflow.attr("create_experiment")(str(name))));
    }
    catch(error_already_set&)
    {
        m_experimentId.clear();
        Utils::print(Utils::Python::handlePythonException(), QtWarningMsg);
        Utils::print("Unable to create MLflow experiment. Please check for server startup errors.", QtWarningMsg);
    }
}

bool CMlflowTrainTask::isExperimentActive() const
{
    // GIL must be held by caller
    try
    {
        object mlflow = import("mlflow");
        object experiment = mlflow.attr("get_experiment")(str(m_experimentId));

        if(experiment.is_none())
            return false;

        std::string stage = extract<std::string>(experiment.attr("lifecycle_stage"));
        return stage == "active";
    }
    catch(error_already_set&)
    {
        PyErr_Clear();
        return false;
    }
}
