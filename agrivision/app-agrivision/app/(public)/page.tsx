import AnimatedImages from "@/components/ui/button";
import Navbar from "@/components/ui/Navbar";
import UploadPanel from "@/components/upload/UploadPanel";
import { ShimmeringText } from "@animate-ui/react/primitives/texts/shimmering";
import {
  TypingText,
  TypingTextCursor,
} from "@animate-ui/react/primitives/texts/typing";
import { Feather } from "lucide-react";

const HomePages = () => {
  return (
    <div>
      <Navbar />
      <main className="relative flex h-auto w-full">
        <div className="w-full h-[800px] ">
          <div className="w-full h-60 flex flex-col items-center">
            <div className="px-4 flex justify-between items-center space-x-4 text-[12px] py-1 text-gray-500 border-[0.1px] border-gray-800/40  bg-gray-300/50 ">
              <ShimmeringText text="AI Crop Disease Detection & Smart Monitoring" />
              <div className="w-7  h-7 bg-black flex items-center justify-center">
                <Feather size={13} color="white"></Feather>
              </div>
            </div>
            <h1 className="text-gray-400 mt-5 text-3xl font-semibold text-center">
              The Future of Farming Starts Here
            </h1>
            <TypingText
              className="text-black text-lg md:text-3xl font-semibold mt-3"
              text={[
                "From Field Data to Smarter Decisions.",
                "See More. Grow Smarter",
                "Your Crops. Your Data. Your Intelligence.",
              ]}
              loop
            >
              <TypingTextCursor />
            </TypingText>
            <p className="text-[12px] max-w-100 px-4 mt-4 text-center">
              Monitor crops, detect diseases early, and transform agricultural
              data into actionable insights with AI-powered precision farming.
            </p>
            <div className="h-14 mt-2 flex items-center justify-center">
              <a href="#upload" className="border px-4 border-gray-500/50 text-[14px] py-1">
                Get Started
              </a>
            </div>
          </div>
        </div>
        <div className="hidden md:block w-full h-auto absolute bottom-10 ">
          <div className="w-full h-auto flex items-center justify-center">
            <div className="w-200 h-50 isolate aspect-video w-96 rounded-xl bg-white/20 shadow-lg ring-1 ring-black/5   z-10 "></div>
          </div>
        </div>
        <AnimatedImages image={"/images/image.png"}></AnimatedImages>
      </main>
      <section id="upload" className="w-full scroll-mt-4 px-4 py-10 md:px-10">
        <h2 className="text-xl font-semibold">Upload Your Images</h2>
        <p className="mt-2 max-w-130 text-sm">
          Add photos of leaves, one leaf per photo. AgriVision looks for signs of disease in each one and tells you what
          needs attention first.
        </p>
        <UploadPanel />
      </section>
    </div>
  );
};

export default HomePages;
