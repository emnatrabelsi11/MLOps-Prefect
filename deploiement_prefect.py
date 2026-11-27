
"""Deploiement et planification des flows Prefect."""

from prefect import serve
from prefect.client.schemas.schedules import CronSchedule

from pipeline_prefect import (
    flow_all,
    flow_train,
    flow_evaluate,
    flow_code,
)


if __name__ == "__main__":

    deployment_all = flow_all.to_deployment(
        name="ml-pipeline-all",
        schedules=[
            CronSchedule(
                cron="0 2 * * *",
                timezone="Africa/Tunis",
            )
        ],
        tags=["mlops", "full-pipeline"],
    )

    deployment_train = flow_train.to_deployment(
        name="ml-pipeline-train",
        schedules=[
            CronSchedule(
                cron="0 4 * * *",
                timezone="Africa/Tunis",
            )
        ],
        tags=["mlops", "training"],
    )

    deployment_evaluate = flow_evaluate.to_deployment(
        name="ml-pipeline-evaluate",
        schedules=[
            CronSchedule(
                cron="0 5 * * *",
                timezone="Africa/Tunis",
            )
        ],
        tags=["mlops", "evaluation"],
    )

    deployment_code = flow_code.to_deployment(
        name="ml-pipeline-code",
        schedules=[
            CronSchedule(
                cron="0 1 * * *",
                timezone="Africa/Tunis",
            )
        ],
        tags=["mlops", "quality"],
    )

    serve(
        deployment_all,
        deployment_train,
        deployment_evaluate,
        deployment_code,
        limit=1,
    )

