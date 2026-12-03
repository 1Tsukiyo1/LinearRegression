using Microsoft.ML;
using Microsoft.ML.Data;

var mlContext = new MLContext(seed: 1);

string dataPath = Path.Combine(
    AppContext.BaseDirectory,
    "Data",
    "data.csv");

if (!File.Exists(dataPath))
{
    Console.WriteLine($"Не найден файл данных: {dataPath}");
    return;
}

IDataView dataView = mlContext.Data.LoadFromTextFile<StudyData>(
    path: dataPath,
    hasHeader: true,
    separatorChar: ',');

var split = mlContext.Data.TrainTestSplit(
    dataView,
    testFraction: 0.2);

var pipeline = mlContext.Transforms
    .Concatenate(
        outputColumnName: "Features",
        nameof(StudyData.StudyHours))
    .Append(mlContext.Regression.Trainers.Sdca(
        labelColumnName: nameof(StudyData.Score),
        maximumNumberOfIterations: 100));

ITransformer model = pipeline.Fit(split.TrainSet);

IDataView predictions = model.Transform(split.TestSet);

var metrics = mlContext.Regression.Evaluate(
    predictions,
    labelColumnName: nameof(StudyData.Score));

Console.WriteLine($"MAE: {metrics.MeanAbsoluteError:F2}");
Console.WriteLine($"R²:  {metrics.RSquared:F2}");

var predictionEngine =
    mlContext.Model.CreatePredictionEngine<StudyData, ScorePrediction>(model);

var input = new StudyData { StudyHours = 5.5f };
var prediction = predictionEngine.Predict(input);

Console.WriteLine(
    $"Если готовиться {input.StudyHours:F1} часа, " +
    $"прогноз оценки: {prediction.PredictedScore:F1}");

float[] hoursToPredict = { 3f, 6f, 10f };

Console.WriteLine("\nПрогнозы для нескольких значений:");
foreach (float hours in hoursToPredict)
{
    var result = predictionEngine.Predict(
        new StudyData { StudyHours = hours });

    Console.WriteLine($"{hours:F1} ч. → {result.PredictedScore:F1} балла");
}

public class StudyData
{
    [LoadColumn(0)]
    public float StudyHours { get; set; }

    [LoadColumn(1)]
    public float Score { get; set; }
}

public class ScorePrediction
{
    [ColumnName("Score")]
    public float PredictedScore { get; set; }
}
