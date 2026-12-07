Modern Approaches to Real-World Time Series Forecasting

Time series forecasting is widely used across industries to predict quantities such as demand, sales, operational volumes, financial performance, and resource requirements. While traditional statistical forecasting techniques are well established, applying forecasting successfully in real-world environments introduces challenges that extend well beyond the textbook modelling of an individual historical series.

Organisations may need to forecast many related series at once, deal with products or activities with very limited history, incorporate changing external conditions, or produce useful forecasts when historical relationships no longer hold. Data may be sparse or intermittent, different series may contain very different amounts of information, and the most appropriate approach may change depending on the required forecast horizon. Practical considerations such as uncertainty, explainability, computational cost, scalability, and ongoing model maintenance are also important when moving from an analytical exercise to a production forecasting system.

Recent developments have introduced alternative ways of approaching these problems. These range from pragmatic forecasting frameworks such as Prophet, through models that learn jointly across collections of related time series, to pretrained time series foundation models which aim to transfer patterns learned from large and diverse datasets to previously unseen forecasting problems.

This research will examine:

    • The key challenges that arise when applying time series forecasting in real-world settings, particularly limited historical data and cold-start forecasting, sparse or intermittent observations, large collections of related series, differing forecast horizons and .

    • How these challenges affect the suitability and reliability of different forecasting approaches, including situations where a model that performs well for one type of series may perform poorly when the characteristics of the forecasting problem change.

    • Modern approaches to addressing these challenges and, at a high level, how they work. This should consider developments such as Prophet, global forecasting models that learn across multiple related series, and emerging pretrained or foundation models, alongside appropriate established approaches for comparison.

    • How different approaches make use of the information available to them, including the history of an individual series, patterns learned across related series, external explanatory information, or knowledge transferred from large collections of other time series.

    • The relative strengths, weaknesses and failure modes of different approaches, considering factors such as data requirements, cold-start performance, scalability across many series, adaptability to changing behaviour, forecast horizon, uncertainty estimation, explainability, computational requirements, and ease of implementation and maintenance.

    • How forecasting approaches should be evaluated in realistic settings, including appropriate baselines, time-based validation, performance across different types of series and forecasting conditions, and the trade-off between incremental forecast accuracy and additional model complexity.

The research should ultimately develop a practical framework for determining which characteristics of a forecasting problem favour different modelling approaches. Rather than seeking a universally superior forecasting technique, the objective is to understand how the nature of the data, the forecasting requirement, and the operational environment should inform the choice of approach.