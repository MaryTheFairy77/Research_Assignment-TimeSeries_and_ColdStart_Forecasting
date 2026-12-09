# Speaker notes backup (Presentation.pptx, saved 9 Dec 2026 14:34)

## Slide 1: Time Series Forecasting

Every day, coming to PwC, I walk past Virgin Active. The fancy one. And it reminds me of a problem that affects so many of us.

We already pay so much for our baseline gym membership, but recently Virgin Active made the executive decision to take away **the people's smoothie points** and rehash the whole points system instead.

Why did they do this? What drove that decision? And why were they so confident it wouldn't hurt their profits, despite upsetting all of us?

Well, I can't tell you what was said in Virgin Active's boardroom. But I can tell you how they'd go about forecasting it, and hopefully by the end of today, that'll make a bit more sense.

Good afternoon everyone, I'm Maryam Abrahams, and today I'll be talking about forecasting in the real world, where the data is messy, limited, and sometimes doesn't exist at all.

But first, let's start with the basics: what time series data actually is.

## Slide 2: Separating signal from noise

Time series data is data that's collected and organized chronologically over time, like daily sales, monthly revenue or customers visiting a store each week. Forecasting with time series data means trying to **separate signal from noise**, and uncovering the underlying trend, seasonality and cyclical components of our data.

But in a real business, it's **never quite as clean** as just interpreting simple components like we did in school. We get new products with no history, long runs of zeros, thousands of related series at once, and forecasting problems that need to work not just a week out, but a month out, a year out, and even tomorrow.

And at the end of the day, a forecasting model is used to **inform business decisions**. So the value it brings has to outweigh what it costs to run, and it has to be easy to explain.

No one model is best at everything. The important thing is understanding **which kind of problem suits which kind of model**, and that's what I'll be tackling today.

## Slide 3: Where real-world data fights back

Going a bit deeper into the sorts of problems we face when forecasting real-world data, there are a few very common ones, with solutions and approaches we're still trying to optimize to this day.

The first problem we'll look at is **intermittent and sparse data**. Sparse data has many zero or null entries. Intermittent observations are data points that show up sporadically: long runs of zeros broken up by occasional, irregular non-zero values. Think of it kind of like a **punctuated equilibrium**: it's stable at zero most of the time, and then there's a spike at an irregular interval. That means the signal relates not only to the **size** of the observations, but also to **when they're likely to occur**.

Because of this, regular smoothing models don't work well. Between sales they decay towards zero, so they end up forecasting one small average that doesn't match any real period, and when a spike does come, the forecast lags behind it. And on top of that, some error metrics, like **mean absolute percentage error, MAPE, break completely**, because we can't divide by zero, **which is why I'll be using WAPE later.**

Another problem we have with real-world data is needing to forecast over **different horizons**. A model that performs well when predicting tomorrow's or next month's sales could perform terribly when predicting next year's, even for the same item, simply because the nature of the modelling question is entirely different. Short-term forecasts benefit more from recent momentum and observations, whereas long-term forecasts have greater uncertainty and rely more heavily on underlying seasonality and the overarching trend. Typically, we choose between a **recursive, direct or multi-output** approach. Recursive means one model predicts one step ahead and feeds that forecast back in to go further, so the errors stack up. Direct means a separate model for each horizon. And multi-output means one model predicts every horizon at once.

And another issue we have with real-world data is **scale**: large collections of related series. Local forecasting approaches might produce excellent results for **ten products, but become expensive and impractical at ten thousand**. Not because fitting each model is hard, but because that's ten thousand separate models to tune, monitor and maintain, and none of them can learn from each other. As data gets larger and larger, it's important to consider the business cost behind modelling and forecasting in the first place, and that's something we'll touch on much more when we get to the modern methods.

And lastly, there's the problem of **limited historical data**. As data scientists, and I guess actuaries and quants as well, we know our models are only as good as the data we've collected to support them, which is why working with limited history can be really hard. Some textbooks give **rules of thumb for minimum sample sizes**, a bit like the n = 30 we all learnt for the central limit theorem, but for time series these are misleading and unsubstantiated in theory or practice. What you actually need depends on how many parameters the model has and how noisy the data is. A seasonal model, for example, needs to see at least a couple of full seasons.

## Slide 4: Cold start: the new smoothie problem

And following on from limited history is one of the most interesting problems with real-world time series, which will be one of the main topics today: **cold start**.

Cold-start forecasting is essentially making predictions for a **new product, customer or location when we have little or no historical information**. Traditional models rely on the series' own history, so with a new product they kind of have nothing to work with. We have to **borrow information from somewhere else**, like metadata or similar products.

There's a **true cold start**, where we have absolutely no history. A **few-shot** cold start, where we have a handful of observations, but not enough to rely on alone. And a **warm start**, where there's finally enough history for the product's own model to take over.

If you think about credibility theory, this is exactly the credibility weighting. With no history we put all the weight on the collective, the similar products. As history builds up, the weight shifts onto the product's own data.

One of the simplest approaches is an analogue, or neighbour-based, method, like **K-nearest neighbours**. Say a smoothie shop like **Kauai** wants to introduce a new flavour. It doesn't have any sales yet, but it knows the ingredients, what it looks like, the price and the size. So we find the **most similar existing smoothies** and use their sales to inform our forecast. 

Obviously, our forecast is **only as good as our similarity measure**.
And you'll see this idea, **forecasting from similar items**, is the main idea behind pretty much all the ways we address cold starts

**Gradient-boosting models** like LightGBM, XGBoost and CatBoost take this further. They're trained on all our products and learn how things like category and price relate to sales, and because they're tree-based they learn those splits themselves rather than us hand-engineering them. So we're shifting the emphasis away from **what the product has done** and towards **what we know about it** and about similar items.

And thinking back to intermittent demand, there's a really interesting approach I came across in my research called **ZIG-MC, zero-inflated gamma Monte Carlo**. It splits the problem in two: **whether** a sale happens, and **how big** it is when it does. So we get a whole range of possible outcomes rather than a single number.

## Slide 5: Global models: one shared model

This brings us quite naturally to **global models**. Traditional models are local: we fit a separate model to every single series. A global model fits **one shared model across all of them**.

A useful way of thinking about it is a **pooled regression**. Instead of training hundreds of models, one for each product, we train **one general kind of store model** that learns from every product the store sells.

That's obviously much more **scalable**, and shorter series get to **borrow information** from longer, more established ones, which is exactly what cold start needs. However, **bigger or more frequent sellers can kind of dominate** the model. And it's a lot **less interpretable**: if we want insights on one particular product, the global model doesn't tell us that directly. It tells us about the store overall.

A middle ground between the global and local, is then partial pooling. Where local is no pooling, global is complete pooling, and partial pooling sits right in between.Each product gets its own estimate, but they all share a prior, so each one gets shrunk towards the store average. As history builds up, the weight shifts onto the product's own data.

## Slide 6: Foundation models: an even bigger cloud

**Foundation models** take this even further. They're trained on huge collections of time series from all sorts of domains, and we can use them **zero-shot**, so without training them on our data at all. Examples are Google's **TimesFM**, Amazon's **Chronos** and Nixtla's **TimeGPT**. It almost acts like an **industry expert, but an automated one**: kind of like an LLM, but for forecasting.

An important distinction, though: **zero-shot doesn't mean zero data**. We still need a few observations to go on, so it's really more of a few-shot approach than a true cold start.

## Slide 7: Prophet: a decomposition you can read

Another interesting modern approach is **Prophet**, from Facebook. It's a **forecasting procedure rather than a model** in itself, and it's quite reminiscent of the **additive models we all learnt** when we first started time series: trend plus seasonality plus a holiday component plus error.

It's really, really good at **seasonality**, which it builds from sine and cosine waves, a Fourier series. And it handles **special days** really well, like **Thanksgiving**, which moves around in late November and has very different sales, but would otherwise just look like a random day in the year.

The issue is that it's **still a local model**, and it needs quite a lot of history before it can learn the seasonality and trend. So it **isn't a cold-start solution**. What Prophet is good at is **messy data**: missing values and shifts in the trend. Outliers, though, should still be cleaned out first.

## Slide 8: Classical methods still earn their place

Now that we've discussed so many modern methods, I wouldn't say classical methods like exponential smoothing and ARIMA are obsolete. 

**Interpretability is where they really shine**, and that's the whole reason we learn them in class. It's easy to take an additive or multiplicative model, break it into its parts, and see directly how each component affects the series.

With **stable data and enough history**, a simple classical model is often **extremely hard to beat**, especially in a business context, because explainability is where our insights shine. Their main weakness is that they're **local**: they aren't scalable, which gets expensive, and they can't borrow from similar products.

## Slide 9: Putting it to the test

To tie this whole presentation together, after a suggestion from David, I put all of this to the test using **Walmart's M5 sales data**. I **simulated new products**, so each model only got to see the first few months of an item's history, **from zero up to twelve months**.

I compared **local classical models, a global LightGBM model, Prophet, Chronos** as the foundation model, and **ZIG-MC**, the Monte Carlo approach.
To measure performance, I used **weighted absolute percentage error, WAPE**, which is basically total error as a share of total sales. Mean absolute percentage error **breaks when sales are zero**, which happens a lot in this dataset. I also looked at **bias**, because **over-forecasting means dead stock, while under-forecasting means stockouts**.

Overall, the **global gradient-boosting model did best, at about 45%**. **Chronos came second, at about 50%**, although it only really became competitive once it had about **three months of history**. **ZIG-MC only just beat the simple baseline.**

**Prophet performed surprisingly terribly**: about **95% overall**, and it was actually **worse with three months of history than with none**, because it tried to extrapolate a trend from almost nothing.

The **local classical models look weak overall**, but that's because with **fewer than three months they have nothing to fit**, so they just fall back to the category average. Once they had a few months, they were actually **close to the global model**.

And I think gradient boosting came out on top because it's the **only one that does both things** we've been talking about: it **pools across every product**, and it **uses what we know about the item**, like its department and price. And that's **without much tuning at all**.

## Slide 10: Forecasting is for people

So, to bring everything together, I think the biggest takeaway is that forecasting is increasingly about **learning from more than just one series' own history**: from related products, from attributes, and from patterns other models have already learnt.

That **doesn't make classical approaches irrelevant**. Simple models can still be extremely effective when we have stable data and enough history.

Ultimately, the objective **isn't to build the most complicated model or get the lowest error score**, like we would in a hackathon. We're trying to **put useful insights into the hands of people who aren't forecasting experts**. So it's about finding an approach that's reliable and useful, and that balances accuracy, complexity and scalability against the decision it's meant to support.

At the end of the day, we just want to **make a good business decision**, and forecasting is a tool to do that. So the next time a gym takes away your smoothie points, just know: someone, somewhere, forecasted that you'd stay anyway.

## Slide 11: Thank you

Thank you.
