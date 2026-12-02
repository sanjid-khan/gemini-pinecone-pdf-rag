
import * as dotenv from 'dotenv';
dotenv.config();

import { PDFLoader } from '@langchain/community/document_loaders/fs/pdf';
import { RecursiveCharacterTextSplitter } from '@langchain/textsplitters';
import { GoogleGenAI } from '@google/genai';
import { Pinecone } from '@pinecone-database/pinecone';

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

const BATCH_SIZE = 5;
const MAX_RETRIES = 3;
const DELAY_MS = 2500;

async function processBatch({
    batch,
    startIndex,
    pineconeIndex,
    ai,
}) {
    for (let attempt = 1; attempt <= MAX_RETRIES; attempt++) {
        try {
            console.log(
                `Processing batch starting at chunk ${startIndex} | Attempt ${attempt}/${MAX_RETRIES}`
            );

            // 1. Prepare embedding payload
            const contentsPayload = batch.map(doc => ({
                parts: [
                    {
                        text: `title: none | text: ${doc.pageContent}`
                    }
                ]
            }));

            // 2. Generate embeddings
            const response = await ai.models.embedContent({
                model: 'gemini-embedding-2',
                contents: contentsPayload,
                config: {
                    outputDimensionality: 768,
                }
            });

            const embeddings = response.embeddings;

            if (!embeddings || embeddings.length !== batch.length) {
                throw new Error('Embedding count does not match batch size.');
            }

            // 3. Prepare Pinecone vectors
            const vectors = embeddings.map((emb, idx) => {
                const metadata = {
                    text: batch[idx].pageContent,
                    source: batch[idx].metadata.source ?? 'Node.pdf',
                };

                const pageNumber =
                    batch[idx].metadata.loc?.pageNumber ??
                    batch[idx].metadata.pageNumber;

                if (pageNumber !== undefined && pageNumber !== null) {
                    metadata.page = pageNumber;
                }

                return {
                    id: `node_chunk_${startIndex + idx}`,
                    values: emb.values,
                    metadata,
                };
            });

            // 4. Upsert vectors
            await pineconeIndex.upsert(vectors);

            console.log(
                `Successfully indexed chunks ${startIndex} - ${startIndex + batch.length - 1}`
            );

            return true;

        } catch (error) {
            console.error(
                `Batch error | Attempt ${attempt}:`,
                error.message
            );

            if (attempt === MAX_RETRIES) {
                console.error('Maximum retry attempts reached.');
                return false;
            }

            // 5. Rate limit handling
            if (
                error.message.includes('429') ||
                error.message.includes('RESOURCE_EXHAUSTED')
            ) {
                console.log('Quota limit reached. Waiting 35 seconds...');
                await sleep(35000);
            } else {
                console.log('Retrying after a short delay...');
                await sleep(2000 * attempt);
            }
        }
    }

    return false;
}

async function indexing() {
    try {
        // 1. Validate environment variables
        if (!process.env.GEMINI_API_KEY) {
            throw new Error('GEMINI_API_KEY missing in .env');
        }

        if (!process.env.PINECONE_API_KEY) {
            throw new Error('PINECONE_API_KEY missing in .env');
        }

        if (!process.env.PINECONE_INDEX_NAME) {
            throw new Error('PINECONE_INDEX_NAME missing in .env');
        }

        // 2. Load PDF
        console.log('Loading PDF...');

        const PDF_PATH = './Node.pdf';
        const pdfLoader = new PDFLoader(PDF_PATH);
        const rawDocs = await pdfLoader.load();

        console.log(`Total PDF pages: ${rawDocs.length}`);

        // 3. Chunking
        console.log('Splitting PDF into chunks...');

        const textSplitter = new RecursiveCharacterTextSplitter({
            chunkSize: 1000,
            chunkOverlap: 200,
        });

        const chunkedDocs = await textSplitter.splitDocuments(rawDocs);

        const filteredDocs = chunkedDocs.filter(
            doc => doc.pageContent && doc.pageContent.trim().length > 0
        );

        console.log(`Total valid chunks to process: ${filteredDocs.length}`);

        if (filteredDocs.length === 0) {
            console.log('No valid chunks found. Nothing to index.');
            return;
        }

        // 4. Initialize SDKs
        const ai = new GoogleGenAI({
            apiKey: process.env.GEMINI_API_KEY,
        });

        const pinecone = new Pinecone({
            apiKey: process.env.PINECONE_API_KEY,
        });

        const pineconeIndex = pinecone.Index(
            process.env.PINECONE_INDEX_NAME
        );

        // 5. Batch processing
        let successfulBatches = 0;
        let failedBatches = 0;
        let successfulChunks = 0;
        const failedBatchRanges = [];

        const totalBatches = Math.ceil(
            filteredDocs.length / BATCH_SIZE
        );

        console.log('\nStarting indexing...\n');

        for (let i = 0; i < filteredDocs.length; i += BATCH_SIZE) {
            const batch = filteredDocs.slice(i, i + BATCH_SIZE);

            const currentBatchNum = Math.floor(i / BATCH_SIZE) + 1;

            console.log(
                `Batch ${currentBatchNum} of ${totalBatches}`
            );

            const success = await processBatch({
                batch,
                startIndex: i,
                pineconeIndex,
                ai,
            });

            if (success) {
                successfulBatches++;
                successfulChunks += batch.length;
            } else {
                failedBatches++;
                failedBatchRanges.push(
                    `${i} - ${i + batch.length - 1}`
                );
            }

            const progress = Math.round(
                ((i + batch.length) / filteredDocs.length) * 100
            );

            console.log(`Progress: ${progress}%\n`);

            // 6. Pause between batches
            if (i + BATCH_SIZE < filteredDocs.length) {
                await sleep(DELAY_MS);
            }
        }

        // 7. Final report
        console.log('================================');
        console.log('INDEXING SUMMARY');
        console.log('================================');

        console.log(`Total PDF pages: ${rawDocs.length}`);
        console.log(`Total valid chunks: ${filteredDocs.length}`);
        console.log(`Total batches: ${totalBatches}`);
        console.log(`Successful batches: ${successfulBatches}`);
        console.log(`Failed batches: ${failedBatches}`);
        console.log(`Successfully indexed chunks: ${successfulChunks}`);

        if (failedBatchRanges.length > 0) {
            console.log('\nFailed batch ranges:');

            failedBatchRanges.forEach(range => {
                console.log(`- Chunks ${range}`);
            });
        }

        if (failedBatches === 0) {
            console.log('\nAll batches indexed successfully!');
        } else {
            console.log('\nIndexing completed with some failed batches.');
        }

        console.log('================================');

    } catch (error) {
        console.error('\nFatal Error during indexing:', error.message);
    }
}

indexing();
