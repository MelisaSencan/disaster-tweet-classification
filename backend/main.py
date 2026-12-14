"""CrisisLens FastAPI routes and error handling."""
from io import BytesIO
from zipfile import ZipFile

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response

from backend.analytics import architectures, dataset_overview, figure_files, report_file
from backend.config import DEVELOPMENT_NOTICE, MODEL_NAMES, Settings
from backend.models import ModelService, Unavailable
from backend.schemas import ArtifactResponse, Comparison, ComparisonItem, ModelID, ModelInfo, Prediction, PredictRequest, Tweet


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_environment()
    service = ModelService(settings)
    app = FastAPI(title="Disaster Tweet Classification Using Deep Learning API", description="Humanitarian text analysis research prototype.")
    app.add_middleware(CORSMiddleware, allow_origins=settings.origins,
                       allow_methods=["GET", "POST"], allow_headers=["Content-Type"])

    @app.exception_handler(RequestValidationError)
    async def validation_error(_request, _error):
        return JSONResponse(status_code=422, content={"detail": "Enter 1–280 characters and select a supported model."})

    @app.get("/api/health")
    def health():
        return {"status": "ok", "mode": "development" if settings.development else "production",
                "notice": DEVELOPMENT_NOTICE if settings.development else None}

    @app.get("/api/models", response_model=list[ModelInfo])
    def models():
        return [service.info(model_id) for model_id in MODEL_NAMES]

    @app.get("/api/models/{model_id}", response_model=ModelInfo)
    def model_detail(model_id: ModelID):
        return service.info(model_id)

    @app.post("/api/predict", response_model=Prediction)
    def predict(request: PredictRequest):
        try:
            return service.predict(request.model_id, request.text)
        except Unavailable as error:
            raise HTTPException(status_code=503, detail=str(error)) from None

    @app.post("/api/compare", response_model=Comparison)
    def compare(request: Tweet):
        items = []
        with service.lock:
            for model_id in MODEL_NAMES:
                model = service.info(model_id)
                try:
                    prediction = service.predict(model_id, request.text)
                    items.append(ComparisonItem(model=model, prediction=prediction))
                except Unavailable as error:
                    items.append(ComparisonItem(model=model, error=str(error)))
        return Comparison(models=items)

    @app.get("/api/dataset/overview")
    def dataset():
        return dataset_overview(settings)

    @app.get("/api/dataset/distribution")
    def distribution():
        data = dataset_overview(settings, with_histogram=True)
        data["downloads"] = figure_files(settings.root / "results/eda/summary.json")
        return data

    @app.get("/api/architectures")
    def architecture():
        return architectures(settings)

    def artifact(kind):
        path, data = report_file(settings, kind)
        return ArtifactResponse(available=bool(path), data=data or None, downloads=figure_files(path))

    @app.get("/api/benchmark", response_model=ArtifactResponse)
    def benchmark():
        return artifact("benchmark")

    @app.get("/api/cross-validation", response_model=ArtifactResponse)
    def cross_validation():
        return artifact("cross-validation")

    def figure_path(report, kind, filename):
        if kind != "dataset":
            report_id = report.parent.name if kind == "benchmark" else report.parent.parent.name
            folder = settings.root / "frontend/public/research-figures" / report_id
            presentation = folder / filename
            if presentation.is_file() and presentation.resolve().is_relative_to(folder.resolve()):
                return presentation
        return report.parent / "figures" / filename

    @app.get("/api/figures/{kind}/{filename}")
    def download(kind: str, filename: str):
        if kind not in {"benchmark", "cross-validation", "dataset"}:
            raise HTTPException(status_code=404, detail="Figure not found.")
        report = (settings.root / "results/eda/summary.json") if kind == "dataset" else report_file(settings, kind)[0]
        if report is None or filename not in figure_files(report):
            raise HTTPException(status_code=404, detail="Figure not found.")
        return FileResponse(figure_path(report, kind, filename), filename=filename)

    @app.get("/api/research-figures.zip")
    def download_research_figures():
        archive = BytesIO()
        with ZipFile(archive, "w") as bundle:
            for kind, directory in (("benchmark", "holdout"), ("cross-validation", "cross-validation")):
                report, _ = report_file(settings, kind)
                if report is not None:
                    for name in figure_files(report):
                        bundle.write(figure_path(report, kind, name), f"{directory}/{name}")
            if not bundle.namelist():
                raise HTTPException(status_code=404, detail="No research figures available.")
        return Response(archive.getvalue(), media_type="application/zip",
                        headers={"Content-Disposition": 'attachment; filename="research-figures.zip"'})

    return app


app = create_app()
