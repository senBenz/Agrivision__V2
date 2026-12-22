"use client";

import { motion } from "motion/react";
type animationimage = {
  image: string;
};
export default function AnimatedImages({ image }: animationimage) {
  return (
    <motion.img
      src={image}
      initial={{ opacity: 0, y: 120 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.8, ease: "easeOut" }}
      className="absolute bottom-0 w-full"
    />
  );
}
