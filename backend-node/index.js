const express = require("express")
const app = express();
require('dotenv').config();
const multer = require("multer")
const upload = multer({ dest: "uploads" })
const PORT = process.env.PORT
const pdfParser = require("pdf-parse")
const fs = require("fs")
const { GoogleGenAI } = require('@google/genai');
const { text } = require("stream/consumers");
const ai = new GoogleGenAI({
    apiKey: process.env.GEMINI_API_KEY
})

app.get("/", (req, res) => {
    res.send("Hello Animesh")
})

const errorMiddleware = (err, req, res, next) => {
    let statusCode = err.statusCode || 500;

    let message = err.message || "Internal Server Error";

    res.status(statusCode).json({
        success: false,
        message,
    });
};

app.use(errorMiddleware)

async function createEmbedded(text) {
    const response = await ai.models.embedContent({
        model: 'gemini-embedding-2',
        contents: text
    })
    return response.embeddings[0].values;
}

function cosineSimilarity(vecA, vecB) {
    let dotProduct = 0;
    for (let i = 0; i < vecA.length; i++) {
        dotProduct = dotProduct + vecA[i] * vecB[i]
    }
    return dotProduct;
}

app.post("/upload", upload.single("pdf"), async (req, res, next) => {
    try {
        const dataBuffer = fs.readFileSync(req.file.path)
        const pdfData = (await pdfParser(dataBuffer))
        const pdfText = pdfData.text;
        const chunks = pdfText.split("\n\n").filter(chunk => chunk.trim() !== '');

        const chunksEmbedding = []
        for (const chunk of chunks) {
            const embedding = await createEmbedded(chunk)

            chunksEmbedding.push({
                text: chunk,
                embedding
            })
        }

        const question = req.body.question ?? '';
        const questionEmbedded = await createEmbedded(question);

        let bestChunk = null;
        let bestScore = -Infinity;

        for (const item of chunksEmbedding) {
            let score = cosineSimilarity(questionEmbedded, item.embedding)

            if (score > bestScore) {
                bestChunk = item.text;
                bestScore = score
            }
        }


        const response = await ai.models.generateContent({
            model: 'gemini-3.5-flash-lite',
            contents: `
            Answer the question using the provided context.

        Context:
        ${bestChunk}

        Question:
        ${question}

        If the answer is not available in the context,
        say that you don't know.
        `
        })

        res.json({
            message: response.text
        })
    } catch (error) {
        next(error)
    }
})

app.listen(PORT, () => {
    console.log("Server running on: ", PORT)
})
